"""``/mask`` / ``/unmask`` のオーケストレーション (HTTP 非依存の中身)。

part の解決 (text / content_hash 参照 / 同梱ファイル) → 各 part を解析 (NER/LLM) →
:meth:`MaskingEngine.mask_parts` で**バンドルで共有する対応表**を作る、までを行う。エラーは
:class:`fastapi.HTTPException` で表現する (エラーの種類：404/422/502/503)。

FastAPI のルーティング (:mod:`src.api.app`) はこの層を呼ぶだけ＝薄い。テストは
:class:`~fastapi.testclient.TestClient` 経由でこの層の分岐を網羅する。
"""

from __future__ import annotations

import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

import openai
from fastapi import HTTPException

from src.api.enums import (
    DETECTION_MODES,
    MASK_LEVELS,
    confidence_to_wire,
    confidences_at_or_above,
)
from src.api.models import (
    AllowlistBody,
    AllowlistEntry,
    AnalyzeRequest,
    AnalyzeResponse,
    ApplyRequest,
    ApplyResponse,
    CandidateGroupEntry,
    DetectorInfo,
    DictionaryBody,
    DictionaryEntry,
    DocumentDetail,
    DocumentInfo,
    DraftBody,
    GroupOccurrence,
    MappingEntry,
    MaskedPart,
    MaskRequest,
    MaskResponse,
    Occurrence,
    Part,
    PendingEntry,
    UnmaskRequest,
    UnmaskResponse,
)
from src.core.document.document_loader import DocumentLoader
from src.detector import detector_version, run_llm_detection
from src.masking import (
    CandidateGroup,
    MaskAllowlist,
    MaskAnalysis,
    MaskDictionary,
    MaskingEngine,
    NerCache,
    content_hash,
    mapping_from_json,
    normalize,
    unmask,
    vote_category,
)
from src.masking.allowlist import load_allowlist_entries, save_allowlist_entries
from src.masking.cache import DocInfo
from src.masking.dictionary import load_entries, save_entries
from src.masking.engine import BundleMaskResult, Candidate
from src.sources.files import load_chunks_from_file

# NER 系統に属さないチャネル (decided_by / 系統別 votes の判定で除外する)。
_NON_NER_CHANNELS = frozenset({"dict", "session", "regex", "collected", "llm"})
# 系統別 votes 表示のカテゴリ優先度 (特別＝人名/社名/商標を上位に)。engine の _CAT_PRIORITY と同順。
_CAT_ORDER = ("人名", "社名", "商標", "連絡先", "地名", "その他")
_CAT_RANK = {c: i for i, c in enumerate(_CAT_ORDER)}


@dataclass
class ApiContext:
    """サーバが 1 プロセスで所有する資源 (起動時にロードする)。"""

    engine: MaskingEngine
    cache: NerCache
    allowlist: MaskAllowlist
    model_names: tuple[str, ...]
    models_ready: bool
    # 辞書・除外リストの YAML パス (エディタ /dictionary・/allowlist の読み書き先)。
    #   None ならエディタは未設定 (GET は空・PUT は 409)。書き込みは api のみ。
    dict_path: str | None = None
    allowlist_path: str | None = None
    # 重い検出 (NER・LLM) を 1 件ずつ通すためのロック。
    #   重いエンドポイントはワーカースレッドで動くので、/mask と analyze が同時に来ると
    #   同じ GiNZA モデルを複数スレッドから使うことになる。それを避けるために順番待ちさせる。
    #   一覧・/health などの軽い要求はこのロックを取らないので、検出中も待たされない。
    detect_lock: threading.Lock = field(default_factory=threading.Lock)


def _normalize_parts(req: MaskRequest) -> list[Part]:
    """``text`` 糖衣を parts へ畳み、各 part がちょうど 1 種 (text/content_hash/file) か検証する。"""
    if req.parts is not None and req.text is not None:
        raise HTTPException(422, "`parts` と `text` は同時に指定できません")
    parts = req.parts
    if parts is None:
        if req.text is None:
            raise HTTPException(422, "`parts` か `text` のいずれかが必要です")
        parts = [Part(id="_", text=req.text)]
    if not parts:
        raise HTTPException(422, "`parts` が空です")
    ids: set[str] = set()
    for p in parts:
        n = sum(x is not None for x in (p.text, p.content_hash, p.file))
        if n != 1:
            raise HTTPException(
                422,
                f"part {p.id!r} は text / content_hash / file のうち"
                "ちょうど 1 つを指定してください",
            )
        if p.id in ids:
            raise HTTPException(422, f"part id が重複しています: {p.id!r}")
        ids.add(p.id)
    return parts


def _resolve_chunks(
    part: Part, ctx: ApiContext, files: dict[str, tuple[str, bytes]]
) -> list[str]:
    """1 part を解析対象チャンク列にする (text / content_hash / 同梱ファイル)。"""
    if part.text is not None:
        return [part.text]
    if part.content_hash is not None:
        chunks = ctx.cache.get_chunks(part.content_hash)
        if chunks is None:
            raise HTTPException(404, f"未取込の content_hash です: {part.content_hash}")
        return chunks
    assert part.file is not None  # _normalize_parts でちょうど 1 種を保証済み
    body = files.get(part.id)
    if body is None:
        raise HTTPException(
            422, f"part {part.id!r} のファイル本体が multipart で送られていません"
        )
    filename, data = body
    ext = Path(filename).suffix.lower()
    if ext not in DocumentLoader.SUPPORTED_EXTENSIONS:
        raise HTTPException(422, f"未対応の拡張子です: {ext or '（なし）'}")
    # DocumentLoader は拡張子でローダーを選ぶ＝一時ファイルに元の拡張子を付けて渡す。
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / f"upload{ext}"
        tmp.write_bytes(data)
        return load_chunks_from_file(tmp)


def _analyze_part(
    ctx: ApiContext,
    chunks: list[str],
    *,
    detection: str,
    flatten: bool,
    mask_level: str,
    refresh: bool = False,
    use_cache: bool = True,
) -> tuple[MaskAnalysis, list[Candidate], list[CandidateGroup]]:
    """1 part を解析し、(解析結果, 自動選択候補, 実体グループ) を返す。

    ``refresh=True`` はキャッシュを無視して NER/LLM とも強制再解析する (結果で上書き)。
    ``use_cache=False`` は NER/LLM ともキャッシュを読みも書きもしない
    (/mask の text の part。使い捨ての入力をキャッシュに溜めないため。_uses_cache を参照)。
    """
    run_ner = detection in ("ner", "both")
    use_llm = detection in ("llm", "both")
    if run_ner and not ctx.models_ready:
        raise HTTPException(
            503, "NER モデルが未ロードです（サーバ起動直後 or ロード失敗）"
        )

    cache = ctx.cache if use_cache else None
    with ctx.detect_lock:
        llm_detection = None
        if use_llm:
            try:
                _, llm_detection = run_llm_detection(
                    cache, chunks, flatten, force=refresh
                )
            except (openai.OpenAIError, ImportError) as e:
                raise HTTPException(
                    502, f"LLM 検出に失敗しました（資格情報・接続を確認）: {e}"
                ) from e

        analysis = ctx.engine.analyze(
            chunks,
            flatten_tables=flatten,
            allowlist=ctx.allowlist,
            ner_cache=cache,
            refresh_cache=refresh,
            llm_detection=llm_detection,
            run_ner=run_ner,
        )
    groups = ctx.engine.group_candidates(analysis.candidates)
    threshold = set(confidences_at_or_above(mask_level))
    selected = [m for g in groups if g.confidence in threshold for m in g.members]
    return analysis, selected, groups


def _system_votes(group: CandidateGroup) -> dict[str, str]:
    """実体グループの票を系統別 (ner / llm) カテゴリにまとめる (pending の ``votes`` 表示用)。"""
    ner_cats: list[str] = []
    llm_cats: list[str] = []
    for ch, label in group.votes:
        cat = vote_category(ch, label)
        if cat is None:
            continue
        if ch == "llm":
            llm_cats.append(cat)
        elif ch not in _NON_NER_CHANNELS:
            ner_cats.append(cat)
    out: dict[str, str] = {}
    if ner_cats:
        out["ner"] = min(ner_cats, key=lambda c: _CAT_RANK.get(c, 99))
    if llm_cats:
        out["llm"] = min(llm_cats, key=lambda c: _CAT_RANK.get(c, 99))
    return out


def _build_pending(
    ctx: ApiContext,
    part_results: list[tuple[MaskAnalysis, list[Candidate], list[CandidateGroup]]],
    parts: list[Part],
    mask_level: str,
) -> list[PendingEntry]:
    """自動マスク閾値未満のレビュー候補をバンドル (全パート) で集約する。

    対象＝マスク可能だが ``mask_level`` 未満、かつ ``微弱`` (既定非表示) ・``除外`` を除いたもの。
    同じ canonical は全パートでまとめ、出現位置は**原文座標** (masked_text と同じ座標系) にする。
    """
    at_or_above = set(confidences_at_or_above(mask_level))
    maskable = set(confidences_at_or_above("faint"))  # 除外は含まれない
    pending_levels = (maskable - at_or_above) - {"微弱"}

    merged: dict[str, PendingEntry] = {}
    order: list[str] = []
    for part_index, (analysis, _sel, groups) in enumerate(part_results):
        for g in groups:
            if g.confidence not in pending_levels:
                continue
            key = normalize(g.surface)
            occ = [
                Occurrence(part=parts[part_index].id, span=(c.start, c.end))
                for c in ctx.engine.original_spans(analysis, g.members, expand=False)
            ]
            if key not in merged:
                order.append(key)
                merged[key] = PendingEntry(
                    surface=g.surface,
                    category=g.category,
                    confidence=confidence_to_wire(g.confidence),
                    occurrences=occ,
                    votes=_system_votes(g),
                )
            else:
                merged[key].occurrences.extend(occ)
    return [merged[k] for k in order]


# --------------------------------------------------------------------------- #
# 共通バリデーション・mapping 整形 (/mask と /analyze・/apply で共有)。
# --------------------------------------------------------------------------- #
def _validate_detection(detection: str) -> None:
    if detection not in DETECTION_MODES:
        raise HTTPException(422, f"未知の detection です: {detection!r}")


def _validate_mask_level(mask_level: str) -> None:
    if mask_level not in MASK_LEVELS:
        raise HTTPException(422, f"未知の mask_level です: {mask_level!r}")


def _validate_models(ctx: ApiContext, models: list[str] | None) -> None:
    if models is not None and set(models) != set(ctx.model_names):
        # 起動時ロードの固定モデルのみ (部分指定は未対応。黙って無視しない)。
        raise HTTPException(
            422,
            "このビルドでは models の部分指定に未対応です"
            f"（利用可能: {list(ctx.model_names)}）。省略してください",
        )


def _wire_mapping(bundle: BundleMaskResult, part_ids: list[str]) -> list[MappingEntry]:
    """BundleMaskResult の entries を wire の MappingEntry に整形する (/mask・/apply 共通)。"""
    return [
        MappingEntry(
            placeholder=e.placeholder,
            category=e.category,
            canonical=e.canonical,
            surfaces=list(e.surfaces),
            confidence=confidence_to_wire(e.confidence),
            decided_by=e.decided_by,
            occurrences=[
                Occurrence(part=part_ids[pi], span=(s, en))
                for pi, s, en in e.occurrences
            ],
        )
        for e in bundle.entries
    ]


# /mask に file で送られた文書の種別。POST /documents のファイル取込と同じ "file" にする
# (種別は入力の形 text / file を表し、どの経路で来たかは問わない)。
# 2026-11-19〜11-30 は "api" で記録していた。その行はそのまま残している。
MASK_SOURCE_KIND = "file"


def _uses_cache(part: Part) -> bool:
    """/mask の part の解析で NER・LLM のキャッシュを使うか。

    file と content_hash の part は使う。text の part は使わない。
    呼び出し側は、何度も送る文書 (キャッシュしたい単位) を file で送り、
    毎回内容が変わる入力 (プロンプトなど) を text で送る、という使い分けを想定している。
    text までキャッシュすると、二度と使わない結果が cache.db に溜まり続けるため。
    """
    return part.text is None


def _record_mask_part(
    ctx: ApiContext,
    part: Part,
    chunks: list[str],
    files: dict[str, tuple[str, bytes]],
) -> None:
    """/mask に file で送られた 1 part を文書として記録し、キャッシュ一覧に出るようにする。

    記録しないと、NER・LLM の結果はキャッシュに入るのに文書一覧には出ない
    (一覧は documents テーブルが起点のため)。それを防ぐために記録する。

    次の場合は記録しない。
      - text の part (キャッシュしないので、一覧に出す意味がない。_uses_cache を参照)。
      - content_hash で参照した part (取込済みなので、すでに記録がある)。
      - 本文が空白だけの part (取込でも 422 にする入力なので、一覧に出す意味がない)。
      - 同じ内容の文書がすでに記録済みの場合。取り込んだときの種別・名前を
        上書きしないため。

    文書名はファイル名にする。
    """
    if part.file is None or not any(c.strip() for c in chunks):
        return
    chash = content_hash(chunks)
    if ctx.cache.get_source(chash) is not None:
        return
    ctx.cache.record_document(chash, MASK_SOURCE_KIND, files[part.id][0], chunks)


def run_mask(
    ctx: ApiContext, req: MaskRequest, files: dict[str, tuple[str, bytes]]
) -> MaskResponse:
    """``POST /mask`` の中身。parts をバンドル共有の対応表でマスクして返す。"""
    _validate_detection(req.detection)
    _validate_mask_level(req.mask_level)
    _validate_models(ctx, req.models)

    parts = _normalize_parts(req)
    # 入力の誤り (404/422) は重い解析の前にまとめて返す。
    part_chunks = [_resolve_chunks(p, ctx, files) for p in parts]
    part_results = [
        _analyze_part(
            ctx,
            chunks,
            detection=req.detection,
            flatten=req.flatten_tables,
            mask_level=req.mask_level,
            refresh=req.refresh,
            use_cache=_uses_cache(p),
        )
        for p, chunks in zip(parts, part_chunks)
    ]
    for p, chunks in zip(parts, part_chunks):
        _record_mask_part(ctx, p, chunks, files)
    bundle = ctx.engine.mask_parts(
        [(analysis, selected) for analysis, selected, _ in part_results]
    )

    masked_parts = [
        MaskedPart(id=p.id, masked_text=text)
        for p, text in zip(parts, bundle.masked_texts)
    ]
    mapping = _wire_mapping(bundle, [p.id for p in parts])
    pending = (
        _build_pending(ctx, part_results, parts, req.mask_level)
        if req.return_pending
        else []
    )
    return MaskResponse(
        status="unconfirmed",
        masked_parts=masked_parts,
        mapping=mapping,
        pending=pending,
        detector=DetectorInfo(
            detection=req.detection,
            models=list(ctx.model_names),
            detector_version=detector_version(),
            mask_level=req.mask_level,
        ),
    )


def run_unmask(req: UnmaskRequest) -> UnmaskResponse:
    """``POST /unmask`` の中身。mapping で LLM 応答テキストを復元する。"""
    entries = mapping_from_json(
        [
            {
                "placeholder": m.placeholder,
                "category": m.category,
                "surfaces": m.surfaces,
                "canonical": m.canonical,
            }
            for m in req.mapping
        ]
    )
    return UnmaskResponse(restored_text=unmask(req.text, entries))


# --------------------------------------------------------------------------- #
# 文書 API：/documents 系。既存の NerCache/DocumentLoader を配線するだけ。
# content_hash はサーバが発行して返す。取込済み文書は /mask の content_hash で参照できる。
# --------------------------------------------------------------------------- #
SUPPORTED_EXTENSIONS: tuple[str, ...] = tuple(
    sorted(DocumentLoader.SUPPORTED_EXTENSIONS)
)


def _doc_info(ctx: ApiContext, d: DocInfo) -> DocumentInfo:
    """cache の DocInfo → wire の DocumentInfo (llm_versions を補って返す)。"""
    return DocumentInfo(
        content_hash=d.content_hash,
        source_kind=d.source_kind,
        source_name=d.source_name,
        char_count=d.char_count,
        chunk_count=d.chunk_count,
        created_at=d.created_at,
        ner_models=list(d.models),
        llm_versions=sorted(ctx.cache.llm_versions(d.content_hash)),
    )


def _find_doc(ctx: ApiContext, chash: str) -> DocInfo | None:
    return next(
        (d for d in ctx.cache.list_documents() if d.content_hash == chash), None
    )


def _ingest_chunks(
    ctx: ApiContext, chunks: list[str], source_kind: str, source_name: str
) -> DocumentInfo:
    """チャンク列を記録し DocumentInfo を返す。content_hash はサーバが発行する。"""
    if not chunks or not any(c.strip() for c in chunks):
        raise HTTPException(422, "取り込むテキストが空です")
    chash = content_hash(chunks)
    ctx.cache.record_document(chash, source_kind, source_name, chunks)
    info = _find_doc(ctx, chash)
    if info is None:  # 記録直後に見つからないのは異常 (保険)。
        raise HTTPException(500, "取り込み後に文書が見つかりませんでした")
    return _doc_info(ctx, info)


def ingest_text(ctx: ApiContext, text: str, source_name: str) -> DocumentInfo:
    """テキストを 1 チャンクとして取り込む (/mask の text 経路と同じ単位)。"""
    return _ingest_chunks(ctx, [text], "text", source_name)


def ingest_file(
    ctx: ApiContext, filename: str, data: bytes, source_name: str | None = None
) -> DocumentInfo:
    """アップロードされたファイルを DocumentLoader でテキスト化・チャンク化して取り込む。

    source_kind は "file" 固定 (サーバはソース非依存＝どこから来たファイルかは問わない)。
    source_name は一覧表示用の任意メタで、省略時はアップロード名 (filename) を使う
    (kb-mcp から取得した元ファイルなどは、クライアントが文書名を source_name で渡せる)。
    """
    ext = Path(filename).suffix.lower()
    if ext not in DocumentLoader.SUPPORTED_EXTENSIONS:
        raise HTTPException(422, f"未対応の拡張子です: {ext or '（なし）'}")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / f"upload{ext}"
        tmp.write_bytes(data)
        chunks = load_chunks_from_file(tmp)
    return _ingest_chunks(ctx, chunks, "file", source_name or filename)


def list_documents(ctx: ApiContext) -> list[DocumentInfo]:
    """キャッシュ済み文書の一覧 (新しい順は cache の実装に従う)。"""
    return [_doc_info(ctx, d) for d in ctx.cache.list_documents()]


def get_document(ctx: ApiContext, chash: str) -> DocumentDetail:
    """1 文書のメタ＋チャンク本文。未取込は 404。"""
    chunks = ctx.cache.get_chunks(chash)
    info = _find_doc(ctx, chash)
    if chunks is None or info is None:
        raise HTTPException(404, f"未取込の content_hash です: {chash}")
    base = _doc_info(ctx, info)
    return DocumentDetail(**base.model_dump(), chunks=chunks)


def delete_document(ctx: ApiContext, chash: str, layer: str | None) -> None:
    """文書を削除。``layer="ner"`` は NER キャッシュのみ破棄 (本文・LLM・draft は残す)。"""
    if layer is None:
        ctx.cache.delete(chash)
    elif layer == "ner":
        ctx.cache.delete_ner(chash)
    else:
        raise HTTPException(422, f"未知の layer です: {layer!r}（ner または省略）")


def patch_document(ctx: ApiContext, chash: str, source_kind: str) -> DocumentInfo:
    """文書メタを更新 (現状 source_kind のみ)。未取込は 404。"""
    info = _find_doc(ctx, chash)
    if info is None:
        raise HTTPException(404, f"未取込の content_hash です: {chash}")
    ctx.cache.set_source_kind(chash, source_kind)
    updated = _find_doc(ctx, chash)
    assert updated is not None  # 直前に存在を確認済み
    return _doc_info(ctx, updated)


# --------------------------------------------------------------------------- #
# レビュー API：/documents/{hash}/analyze・/apply・/draft。
# analyze/apply は取込済みチャンクを (NER キャッシュ越しに) 解析し直す＝ステートレス。
# span は解析 (平坦化後) 座標で、analyze の occurrences と apply の selection は同座標系。
# --------------------------------------------------------------------------- #
def _require_chunks(ctx: ApiContext, chash: str) -> list[str]:
    chunks = ctx.cache.get_chunks(chash)
    if chunks is None:
        raise HTTPException(404, f"未取込の content_hash です: {chash}")
    return chunks


def _group_votes(group: CandidateGroup) -> dict[str, str]:
    """実体グループの票を {channel: ラベル (重複は ' / ' 連結)} にまとめる (表示用)。"""
    per_channel: dict[str, list[str]] = {}
    for ch, label in group.votes:
        labels = per_channel.setdefault(ch, [])
        if label not in labels:
            labels.append(label)
    return {ch: " / ".join(labels) for ch, labels in per_channel.items()}


def run_analyze(ctx: ApiContext, chash: str, req: AnalyzeRequest) -> AnalyzeResponse:
    """``POST /documents/{hash}/analyze``＝候補一覧＋既定選択を返す。"""
    chunks = _require_chunks(ctx, chash)
    _validate_detection(req.detection)
    _validate_mask_level(req.mask_level)
    _validate_models(ctx, req.models)
    _analysis, selected, groups = _analyze_part(
        ctx,
        chunks,
        detection=req.detection,
        flatten=req.flatten_tables,
        mask_level=req.mask_level,
        refresh=req.refresh,
    )
    group_entries = [
        CandidateGroupEntry(
            surface=g.surface,
            category=g.category,
            confidence=confidence_to_wire(g.confidence),
            count=g.count,
            votes=_group_votes(g),
            occurrences=[
                GroupOccurrence(
                    span=(m.start, m.end),
                    confidence=confidence_to_wire(m.confidence),
                )
                for m in g.members
            ],
        )
        for g in groups
    ]
    auto = list(dict.fromkeys((c.start, c.end) for c in selected))
    return AnalyzeResponse(
        groups=group_entries, auto_selection=auto, text=_analysis.text
    )


def run_apply(ctx: ApiContext, chash: str, req: ApplyRequest) -> ApplyResponse:
    """``POST /documents/{hash}/apply``＝選択 span からマスク結果を作る。

    analyze と同じ検出条件で解析し直し (NER はキャッシュ命中で一瞬)、選択に一致する候補だけを
    出現ごと (expand=False) でマスクする。mapping は /mask と同じ形＝そのまま /unmask に渡せる。
    """
    chunks = _require_chunks(ctx, chash)
    _validate_detection(req.detection)
    _validate_models(ctx, req.models)
    analysis, _selected, _groups = _analyze_part(
        ctx,
        chunks,
        detection=req.detection,
        flatten=req.flatten_tables,
        mask_level="strong",  # apply は selection を使うので閾値は無関係 (既定でよい)
    )
    sel = {(s, e) for s, e in req.selection}
    selected = [c for c in analysis.candidates if (c.start, c.end) in sel]
    bundle = ctx.engine.mask_parts([(analysis, selected)], expand=False)
    return ApplyResponse(
        masked_text=bundle.masked_texts[0],
        mapping=_wire_mapping(bundle, ["_"]),
    )


def get_document_draft(ctx: ApiContext, chash: str) -> DraftBody:
    """``GET /documents/{hash}/draft``＝手動選択差分を返す (無ければ空)。未取込は 404。"""
    _require_chunks(ctx, chash)
    draft = ctx.cache.get_draft(chash)
    if draft is None:
        return DraftBody()
    added, removed = draft
    return DraftBody(added=sorted(added), removed=sorted(removed))


def save_document_draft(ctx: ApiContext, chash: str, body: DraftBody) -> DraftBody:
    """``PUT /documents/{hash}/draft``＝手動選択差分を保存する。未取込は 404。"""
    _require_chunks(ctx, chash)
    ctx.cache.save_draft(
        chash,
        {(s, e) for s, e in body.added},
        {(s, e) for s, e in body.removed},
    )
    return get_document_draft(ctx, chash)


# --------------------------------------------------------------------------- #
# 辞書・除外リスト API：/allowlist・/dictionary (エディタ)。load/save_*entries を配線する。
# PUT 後は ctx の allowlist / engine.dictionary を再ロードし、以降の analyze/mask に即反映。
# 書き込みは api のみ。パス未設定なら GET は空・PUT は 409。
# --------------------------------------------------------------------------- #
def _require_path(path: str | None, what: str) -> str:
    if path is None:
        raise HTTPException(409, f"{what} の保存先が未設定です（サーバ構成を確認）")
    return path


def get_allowlist(ctx: ApiContext) -> AllowlistBody:
    """``GET /allowlist``＝除外リストを構造のまま返す (ファイル未作成なら空)。"""
    path = _require_path(ctx.allowlist_path, "除外リスト")
    if not Path(path).exists():
        return AllowlistBody()
    return AllowlistBody(
        entries=[AllowlistEntry(**e) for e in load_allowlist_entries(path)]
    )


def put_allowlist(ctx: ApiContext, body: AllowlistBody) -> AllowlistBody:
    """``PUT /allowlist``＝除外リストを保存し、ctx.allowlist を再ロードする。"""
    path = _require_path(ctx.allowlist_path, "除外リスト")
    save_allowlist_entries(path, [e.model_dump() for e in body.entries])
    ctx.allowlist = MaskAllowlist.load(path)  # 以降の analyze/mask に即反映
    return get_allowlist(ctx)


def get_dictionary(ctx: ApiContext) -> DictionaryBody:
    """``GET /dictionary``＝マスク辞書を構造のまま返す (ファイル未作成なら空)。"""
    path = _require_path(ctx.dict_path, "マスク辞書")
    if not Path(path).exists():
        return DictionaryBody()
    return DictionaryBody(entries=[DictionaryEntry(**e) for e in load_entries(path)])


def put_dictionary(ctx: ApiContext, body: DictionaryBody) -> DictionaryBody:
    """``PUT /dictionary``＝マスク辞書を保存し、engine.dictionary を再ロードする。"""
    path = _require_path(ctx.dict_path, "マスク辞書")
    save_entries(path, [e.model_dump() for e in body.entries])
    ctx.engine.dictionary = MaskDictionary.load(path)  # 以降の analyze/mask に即反映
    return get_dictionary(ctx)
