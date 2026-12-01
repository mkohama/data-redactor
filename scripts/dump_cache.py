"""cache.db にキャッシュされている文書を、孤児も含めて一覧するスクリプト。

なぜ必要か:
  GET /documents（UI のキャッシュ一覧も同じ）は documents テーブルを起点に引くため、
  documents に行が無い文書は出てこない。2026-11-19 より前の API の POST /mask は、
  重い層（NER・LLM）の結果を ner / llm_detection に保存する一方で record_document を
  呼ばなかったので、/mask だけで処理した文書は「キャッシュは効いているのに一覧に出ない」
  状態で残っている（孤児）。
  このスクリプトは 4 テーブル（documents / ner / llm_detection / mask_draft）すべてから
  content_hash を集めるので、その取りこぼしを含めた実体が見える。

孤児の本文について:
  documents が無いと chunks_json（チャンク本文）も無いが、ner の analysis_json に解析対象
  テキストが入っているので、そこから本文プレビューを復元する。ner 行も無い（LLM だけ実行した、
  あるいは mask_draft だけ残った）場合は本文を復元できない。

依存は標準ライブラリだけ（sqlite3 / json / argparse）。仮想環境もプロジェクトの import も
不要なので、実機のホストでも API コンテナの中でもそのまま実行できる。

使い方:
    # 開発機（既定で data/cache.db を読む）
    uv run python scripts/dump_cache.py

    # 孤児だけ・ファイルへ書き出す（Windows のコンソールは cp932 で化けるため）
    uv run python scripts/dump_cache.py --orphans-only --out cache_dump.txt

    # 実機の API コンテナの中で実行する（イメージに scripts/ は入っていないので標準入力で渡す）
    docker compose exec -T data-redactor-api python - /app/data/cache.db \
        < scripts/dump_cache.py

    # 機械処理向け（JSON。本文は preview のみ）
    python scripts/dump_cache.py --json

    # 1 エントリの本文を見る（content_hash は先頭一致でよい）。
    # キャッシュ 1 エントリ ＝ /mask の part 1 つなので、その part に何が入っていたかが分かる。
    uv run python scripts/dump_cache.py --show 2b5107017ae1 --out part.txt
    uv run python scripts/dump_cache.py --show 2b5107017ae1 --head 0 --out part.txt  # 全文

    # 孤児を文書として登録し直し、UI のキャッシュ一覧に出す（まず確認表示、次に --yes で実行）。
    # 復元できない孤児（本文が残っていないもの）は、そのあと --delete-orphans で消せる。
    uv run python scripts/dump_cache.py --restore-orphans
    uv run python scripts/dump_cache.py --restore-orphans --yes

    # 孤児を掃除する（まず確認表示、次に --yes で実行）。
    # 1 件だけ消すなら API の DELETE /documents/<hash> でもよい（4 テーブルまとめて消える）。
    uv run python scripts/dump_cache.py --delete-orphans
    uv run python scripts/dump_cache.py --delete-orphans --yes

    # 2026-12-01 より前に種別 "api" で記録した、/mask に file で送られた文書を "file" に直す
    # （まず確認表示、次に --yes で実行）。text の part の行は "api" のまま残る。
    uv run python scripts/dump_cache.py --relabel-api-files
    uv run python scripts/dump_cache.py --relabel-api-files --yes

    # ファイルを縮める（VACUUM）。行を消しただけではファイルは小さくならないので、
    # 画面や API でキャッシュを消した後に実行する。孤児の削除と一緒なら --delete-orphans --yes --vacuum。
    # 書き込みを排他ロックするので API を止めてから実行する。一時的に同じくらいの空きディスクが要る。
    uv run python scripts/dump_cache.py --vacuum

    # 実機で縮める。make docker-vacuum が次の 3 行を行う
    # （API を止め、同じイメージの使い捨てコンテナで実行し、API を起動し直す）
    docker compose stop data-redactor-api
    docker compose run --rm --no-deps -T data-redactor-api python - /app/data/cache.db \
        --vacuum < scripts/dump_cache.py
    docker compose start data-redactor-api
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

# 集計対象のテーブル。content_hash 列を持つものすべて（documents に無い hash も拾うため）。
_TABLES = ("documents", "ner", "llm_detection", "mask_draft")

# 復元した文書の種別と、文書名に使う本文の先頭の文字数。
# 孤児は 2026-11-19 より前に /mask で処理されたもの (ほとんどが text の part) なので、
# 2026-11-19〜11-30 の API が /mask の入力を記録したときと同じ "api" にする。
# 文書名は本文の先頭にする。その期間に /mask の text を記録したときの文書名もこの形
# (本文の先頭 40 文字) だった。
_RESTORE_SOURCE_KIND = "api"
_RESTORE_NAME_HEAD = 40

# --relabel-api-files で使う。2026-12-01 から、/mask に file で送った文書は種別 "file" で
# 記録する。それより前に "api" で記録した file の行を "file" に直す。
_API_KIND = "api"
_FILE_KIND = "file"
# 対応する拡張子 (src/constants.py の SUPPORTED_DOCUMENT_EXTENSIONS と同じ。
# このスクリプトはプロジェクトを import しないので写している。一致はテストで確かめる)。
_SUPPORTED_EXTENSIONS = frozenset(
    {".txt", ".md", ".pdf", ".xlsx", ".xlsm", ".xls", ".pptx", ".docx", ".html", ".xml"}
)


def _content_hash(chunks: list[str]) -> str:
    """チャンク列の内容ハッシュ。src/masking/hashing.py の content_hash と同じ計算。

    このスクリプトはプロジェクトを import せずに動かすので、同じ処理をここにも持つ。
    両者が一致することは tests/test_dump_cache.py で確かめている。
    """
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _preview(text: str, width: int) -> str:
    """本文を 1 行のプレビューにする（改行・タブ・連続空白は空白 1 つに潰す）。"""
    flat = " ".join(text.split())
    return flat[:width] + ("…" if len(flat) > width else "")


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    """テーブルの有無を返す。古い cache.db には llm_detection 等が無いことがある。"""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _body_text(
    conn: sqlite3.Connection, content_hash: str, doc_row: tuple | None
) -> str:
    """1 文書の本文を返す。documents のチャンクが最優先で、無ければ ner の解析結果から復元する。"""
    if doc_row is not None and doc_row[6]:
        return "".join(json.loads(doc_row[6]))
    return next((t for r in _ner_texts(conn, content_hash) for t in r[:2] if t), "")


def _progress(i: int, total: int, content_hash: str) -> None:
    """進み具合を標準エラーに 1 行出す。

    cache.db が大きいと 1 件ごとに時間がかかり、何も出ないと止まって見えるため。
    標準エラーに出すので、--out で結果をファイルに書いても進み具合は画面に出る。
    """
    print(
        f"[{i}/{total}] {content_hash[:12]} を読み込み中…", file=sys.stderr, flush=True
    )


def collect(conn: sqlite3.Connection, preview_width: int) -> list[dict]:
    """cache.db の全 content_hash を集め、1 文書 1 dict のリストにする（新しい順）。"""
    tables = [t for t in _TABLES if _table_exists(conn, t)]
    hashes: set[str] = set()
    for t in tables:
        hashes |= {r[0] for r in conn.execute(f"SELECT DISTINCT content_hash FROM {t}")}

    docs = {
        r[0]: r
        for r in conn.execute(
            "SELECT content_hash, source_kind, source_name, char_count, chunk_count, "
            "created_at, chunks_json FROM documents"
        )
    }

    rows: list[dict] = []
    for i, h in enumerate(sorted(hashes), 1):
        _progress(i, len(hashes), h)
        d = docs.get(h)
        # モデル名は索引だけで引ける (大きな analysis_json の行を読まずに済む)。
        models = sorted(
            {
                r[0]
                for r in conn.execute(
                    "SELECT model FROM ner WHERE content_hash=?", (h,)
                )
            }
        )
        # 本文と日時のために ner の行を読むのは、documents に無い孤児のときだけ。
        ner = _ner_texts(conn, h) if d is None else []
        llm = (
            conn.execute(
                "SELECT DISTINCT detector_version, created_at FROM llm_detection "
                "WHERE content_hash=? ORDER BY created_at",
                (h,),
            ).fetchall()
            if "llm_detection" in tables
            else []
        )
        has_draft = (
            "mask_draft" in tables
            and conn.execute(
                "SELECT 1 FROM mask_draft WHERE content_hash=?", (h,)
            ).fetchone()
            is not None
        )

        if d is not None:
            text = "".join(json.loads(d[6])) if d[6] else ""
            created = d[5]
        else:
            text = next((t for r in ner for t in r[:2] if t), "")
            created = min([r[2] for r in ner if r[2]] + [r[1] for r in llm], default="")
        rows.append(
            {
                "content_hash": h,
                "registered": d is not None,
                "source_kind": d[1] if d is not None else None,
                "source_name": d[2] if d is not None else None,
                "char_count": d[3] if d is not None else len(text),
                "chunk_count": d[4] if d is not None else None,
                "ner_models": models,
                "llm_versions": sorted({r[0] for r in llm}),
                "has_draft": has_draft,
                "created_at": created,
                "preview": _preview(text, preview_width),
            }
        )

    rows.sort(key=lambda r: r["created_at"], reverse=True)
    return rows


def render(rows: list[dict], db_path: str) -> str:
    """人が読む一覧テキストにする。孤児（documents 未登録）は行頭に ※ を付ける。"""
    n_registered = sum(1 for r in rows if r["registered"])
    out = [
        f"cache.db: {db_path}",
        f"文書 {len(rows)} 件（documents 登録済み {n_registered} / "
        f"未登録 {len(rows) - n_registered}）",
        "",
    ]
    for r in rows:
        mark = "  " if r["registered"] else "※"
        chunks = f"/{r['chunk_count']}chunk" if r["chunk_count"] is not None else ""
        name = r["source_name"] or "(documents 未登録)"
        kind = r["source_kind"] or "-"
        out.append(f"{mark} {r['created_at'] or '(日時不明)'}  {r['content_hash']}")
        out.append(f"    名前 : {name}  [{kind}]  {r['char_count']}字{chunks}")
        out.append(f"    NER  : {', '.join(r['ner_models']) or '（なし）'}")
        out.append(f"    LLM  : {', '.join(r['llm_versions']) or '（なし）'}")
        if r["has_draft"]:
            out.append("    draft: あり（手動選択差分）")
        out.append(
            f"    本文 : {r['preview'] or '（復元不可：ner 行が無く本文が残っていない）'}"
        )
        out.append("")
    out.append(
        "※ = documents に未登録。GET /documents・UI のキャッシュ一覧には出ない。"
    )
    return "\n".join(out) + "\n"


def show(conn: sqlite3.Connection, prefix: str, head: int) -> str:
    """1 文書の本文を全文（または先頭 head 文字）表示する。content_hash は先頭一致で指定する。

    キャッシュ 1 エントリ ＝ /mask の part 1 つなので、本文を見れば「その part に何が入って
    いたか」が分かる。1 エントリの中に文書の見出しが何度も現れるなら、呼び出し側が複数の
    文書を 1 つの part に連結して送っている（＝ファイル単位のキャッシュが効かない）。
    その判定材料として、先頭行と同じ行が本文中に何回現れるかも数える。
    """
    hashes = sorted(
        {
            r[0]
            for t in _TABLES
            if _table_exists(conn, t)
            for r in conn.execute(
                f"SELECT DISTINCT content_hash FROM {t} WHERE content_hash LIKE ?",
                (prefix + "%",),
            )
        }
    )
    if not hashes:
        return f"該当する content_hash がありません: {prefix}\n"
    if len(hashes) > 1:
        listed = "\n".join(f"  {h}" for h in hashes)
        return f"content_hash の指定があいまいです（{len(hashes)} 件一致）:\n{listed}\n"

    h = hashes[0]
    doc = conn.execute(
        "SELECT content_hash, source_kind, source_name, char_count, chunk_count, "
        "created_at, chunks_json FROM documents WHERE content_hash=?",
        (h,),
    ).fetchone()
    text = _body_text(conn, h, doc)

    lines = text.splitlines()
    first = next((line for line in lines if line.strip()), "")
    repeats = sum(1 for line in lines if line == first) if first else 0

    out = [
        f"content_hash : {h}",
        f"documents    : {'登録あり（' + str(doc[2]) + '）' if doc else '未登録'}",
        f"本文         : {len(text)}字 / {len(lines)}行",
        f"先頭行       : {first}",
        f"先頭行と同じ行の出現回数: {repeats}"
        + ("（1 なら 1 文書・2 以上なら複数文書の連結を疑う）" if repeats else ""),
        "-" * 70,
    ]
    body = text if head <= 0 else text[:head]
    out.append(body)
    if head > 0 and len(text) > head:
        out.append(f"…（残り {len(text) - head} 字は省略。全文は --head 0）")
    return "\n".join(out) + "\n"


def _orphan_hashes(conn: sqlite3.Connection) -> list[str]:
    """documents に行が無い content_hash を、documents 以外のテーブルから集める。"""
    tables = [t for t in _TABLES if _table_exists(conn, t) and t != "documents"]
    return sorted(
        {
            r[0]
            for t in tables
            for r in conn.execute(
                f"SELECT DISTINCT content_hash FROM {t} WHERE content_hash NOT IN "
                "(SELECT content_hash FROM documents)"
            )
        }
    )


# ner の解析結果から本文と日時だけを取り出す SQL。
# analysis_json は全トークンの情報を含み、大きな文書だと 1 行で数十 MB になる。Python で丸ごと
# json.loads すると時間もメモリも食うので、SQLite の json_extract で本文だけを取り出す。
# 同じ行の created_at も一緒に読むのは、大きな行は読むだけで重いので 1 回で済ませるため
# (created_at は analysis_json より後ろの列なので、別に読むと大きな行をもう一度たどることになる)。
_SQL_NER_TEXTS = (
    "SELECT json_extract(analysis_json, '$.original_text'), "
    "json_extract(analysis_json, '$.text'), created_at "
    "FROM ner WHERE content_hash=?"
)


def _ner_texts(
    conn: sqlite3.Connection, content_hash: str
) -> list[tuple[str | None, str | None, str]]:
    """ner 行ごとの (original_text, text, created_at) を返す。

    json_extract が使えない古い SQLite では、Python の json で読む (遅いが結果は同じ)。
    """
    try:
        return conn.execute(_SQL_NER_TEXTS, (content_hash,)).fetchall()
    except sqlite3.OperationalError:
        rows = []
        for analysis_json, created_at in conn.execute(
            "SELECT analysis_json, created_at FROM ner WHERE content_hash=?",
            (content_hash,),
        ):
            analysis = json.loads(analysis_json)
            rows.append(
                (analysis.get("original_text"), analysis.get("text"), created_at)
            )
        return rows


def _recover(
    conn: sqlite3.Connection, content_hash: str
) -> tuple[str | None, str, str]:
    """孤児 1 件の (復元した本文, 表示用の本文, 最初にキャッシュされた日時) を返す。

    ner の analysis_json には解析した本文 (original_text と、表を平文化した後の text) が
    残っている。/mask の text 入力は 1 チャンクなので、本文から hash を計算し直して
    元の content_hash と一致すれば、その本文が元の入力そのものだと確かめられる。

    復元した本文が None になる (復元できない) のは次の場合。
      - ner 行が無い (LLM だけ実行した、手動選択の記録だけが残った)。
      - 複数チャンクの入力 (ファイルなど)。本文はつながった形でしか残っておらず、
        チャンクの区切りが分からないので hash が一致しない。
    表示用の本文は、復元できなくても残っている本文があればそれを返す (無ければ空)。
    日時は ner と llm_detection の created_at のうち最も古いもの。
    """
    recovered: str | None = None
    shown = ""
    times: list[str] = []
    for original_text, text, created_at in _ner_texts(conn, content_hash):
        if created_at:
            times.append(created_at)
        for candidate in (original_text, text):
            if not candidate:
                continue
            shown = shown or candidate
            if recovered is None and _content_hash([candidate]) == content_hash:
                recovered = candidate
    if _table_exists(conn, "llm_detection"):
        row = conn.execute(
            "SELECT MIN(created_at) FROM llm_detection WHERE content_hash=?",
            (content_hash,),
        ).fetchone()
        if row[0]:
            times.append(row[0])
    return recovered, recovered or shown, min(times, default="")


def restore_orphans(conn: sqlite3.Connection, execute: bool) -> str:
    """孤児を documents に登録し直し、GET /documents と UI のキャッシュ一覧に出るようにする。

    孤児は、以前の API が /mask の入力を documents に記録していなかったために生まれた
    (NER・LLM の結果はキャッシュに入っているのに一覧に出ない)。本文を復元できたものを、
    次の形で登録する (2026-11-19〜11-25 の API が /mask の text を記録したときと同じ形)。

        種別     "api"
        文書名   本文の先頭 40 文字 (改行は空白)
        日時     最初にキャッシュされた日時 (復元した日時ではなく)

    ``execute=False`` なら登録せずに対象を並べるだけ (既定)。実際に登録するのは ``--yes`` を
    付けたときだけ。documents に行を足すだけで、ner などのキャッシュには触れない。

    cache.db が大きいと時間がかかるので、進み具合を標準エラーに出す
    (--out で結果をファイルに書いても、進み具合は画面に出る)。
    """
    orphans = _orphan_hashes(conn)
    if not orphans:
        return "孤児はありません。登録し直すものはありません。\n"

    # (content_hash, 本文, 最初にキャッシュされた日時)
    restorable: list[tuple[str, str, str]] = []
    lost: list[tuple[str, str]] = []  # (content_hash, 表示用の本文)
    for i, h in enumerate(orphans, 1):
        _progress(i, len(orphans), h)
        text, shown, first_at = _recover(conn, h)
        if text is None:
            lost.append((h, shown))
        else:
            restorable.append((h, text, first_at))

    out = [f"復元できる孤児 {len(restorable)} 件:"]
    for h, text, _ in restorable:
        out.append(f"  {h[:12]}  {_preview(text, _RESTORE_NAME_HEAD)}")
    if lost:
        out.append("")
        out.append(
            f"復元できない孤児 {len(lost)} 件"
            "（本文が残っていない、または複数チャンクで区切りが分からない）:"
        )
        for h, shown in lost:
            out.append(f"  {h[:12]}  {_preview(shown, 40) or '（本文なし）'}")
        out.append("これらは一覧に出せません。不要なら --delete-orphans で消せます。")

    if not execute:
        out.append("")
        out.append("これは確認表示です。実際に登録するには --yes を付けてください。")
        return "\n".join(out) + "\n"

    print(f"{len(restorable)} 件を登録中…", file=sys.stderr, flush=True)
    with conn:  # まとめて 1 トランザクション（途中で失敗したら全部戻す）
        conn.executemany(
            "INSERT OR IGNORE INTO documents "
            "(content_hash, source_kind, source_name, char_count, chunk_count, "
            "created_at, chunks_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    h,
                    _RESTORE_SOURCE_KIND,
                    _preview(text, _RESTORE_NAME_HEAD),
                    len(text),
                    1,
                    first_at,
                    json.dumps([text], ensure_ascii=False),
                )
                for h, text, first_at in restorable
            ],
        )
    out.append("")
    out.append(f"{len(restorable)} 件を登録しました。UI のキャッシュ一覧に出ます。")
    return "\n".join(out) + "\n"


def delete_orphans(conn: sqlite3.Connection, execute: bool) -> str:
    """孤児（documents に行が無い content_hash）を 4 テーブルから削除する。

    ``execute=False`` なら消さずに対象を並べるだけ（既定）。実際に削除するのは ``--yes`` を
    付けたときだけにしている。確認プロンプトを出さないのは、このスクリプトをコンテナへ
    標準入力で流し込んで実行するため（stdin がスクリプト本体で埋まり、入力を読めない）。

    documents に行がある文書には触れない。消すのは解析結果だけで、元ファイルには影響しない
    （同じ内容を送り直せば再解析されて入り直す）。
    """
    tables = [t for t in _TABLES if _table_exists(conn, t)]
    targets = _orphan_hashes(conn)
    if not targets:
        return "孤児はありません。削除するものはありません。\n"

    out = [f"孤児 {len(targets)} 件:"]
    total = {t: 0 for t in tables if t != "documents"}
    for i, h in enumerate(targets, 1):
        _progress(i, len(targets), h)
        counts = {
            t: conn.execute(
                f"SELECT COUNT(*) FROM {t} WHERE content_hash=?", (h,)
            ).fetchone()[0]
            for t in total
        }
        for t, n in counts.items():
            total[t] += n
        body = _body_text(conn, h, None)
        detail = " ".join(f"{t}={n}" for t, n in counts.items() if n)
        out.append(f"  {h[:12]}  {detail}  {_preview(body, 40) or '（本文なし）'}")

    out.append("")
    out.append("削除する行数: " + ", ".join(f"{t} {n}行" for t, n in total.items()))

    if not execute:
        out.append("")
        out.append("これは確認表示です。実際に削除するには --yes を付けてください。")
        return "\n".join(out) + "\n"

    print(f"{len(targets)} 件を削除中…", file=sys.stderr, flush=True)
    with conn:  # まとめて 1 トランザクション（途中で失敗したら全部戻す）
        for t in total:
            conn.executemany(
                f"DELETE FROM {t} WHERE content_hash=?", [(h,) for h in targets]
            )
    out.append("")
    out.append("削除しました。")
    return "\n".join(out) + "\n"


def _is_api_file_row(name: str, chunks_json: str | None) -> bool:
    """種別 "api" の行が、/mask に file で送られた文書か (text の part ではないか)。

    2026-11-19〜11-26 の API は /mask の text の part も種別 "api" で記録していた。
    その文書名は本文の先頭 40 文字 (空白をつぶし、超えたら "…") で、file の part の文書名は
    ファイル名だった。そこで次の両方を満たす行を file の行とみなす。
      - 文書名が、対応する拡張子で終わる (ファイル名の形)。
      - 文書名が、本文の先頭から作った名前と一致しない。
        text の本文がファイル名そのもの (例: "仕様書.md") だと、名前が拡張子で終わる。
        それを file と取り違えないため。

    引数:
      name: documents.source_name。
      chunks_json: documents.chunks_json (チャンクの JSON 配列)。
    戻り値:
      file の行なら True。
    """
    if Path(name).suffix.lower() not in _SUPPORTED_EXTENSIONS:
        return False
    text = "".join(json.loads(chunks_json)) if chunks_json else ""
    return name != _preview(text, _RESTORE_NAME_HEAD)


def relabel_api_files(conn: sqlite3.Connection, execute: bool) -> str:
    """種別 "api" のうち、/mask に file で送られた文書の行を種別 "file" に直す。

    2026-12-01 から、/mask に file で送った文書は種別 "file" で記録する (POST /documents の
    ファイル取込と同じ)。それより前に "api" で記録した行を、同じ種別にそろえるために使う。
    見分け方は _is_api_file_row を参照。text の part の行は "api" のまま残る
    (不要なら画面から消す目印になる)。

    引数:
      conn: cache.db の接続。execute=True のときは書き込みで開いたもの。
      execute: False なら書き換えずに対象を並べるだけ (既定)。True なら書き換える (--yes)。
    戻り値:
      表示用の文字列 (書き換える行・残す行の一覧)。
    """
    rows = conn.execute(
        "SELECT content_hash, source_name, chunks_json FROM documents "
        "WHERE source_kind = ? ORDER BY created_at",
        (_API_KIND,),
    ).fetchall()
    files = [(h, name) for h, name, cj in rows if _is_api_file_row(name, cj)]
    others = [(h, name) for h, name, cj in rows if not _is_api_file_row(name, cj)]

    out = [
        f'種別 "api" の行 {len(rows)} 件のうち、file として送られた文書 {len(files)} 件:'
    ]
    out += [f"  {h[:12]}  {name}" for h, name in files]
    out.append("")
    out.append(
        f'"api" のまま残す行 {len(others)} 件 (text の part と、11-19 より前の孤児から復元した行):'
    )
    out += [f"  {h[:12]}  {name}" for h, name in others]

    if not execute:
        out.append("")
        out.append(
            'これは確認表示です。実際に "file" に直すには --yes を付けてください。'
        )
        return "\n".join(out) + "\n"

    with conn:  # まとめて 1 トランザクション
        conn.executemany(
            "UPDATE documents SET source_kind = ? WHERE content_hash = ? AND source_kind = ?",
            [(_FILE_KIND, h, _API_KIND) for h, _ in files],
        )
    out.append("")
    out.append(f'{len(files)} 件を種別 "file" に直しました。')
    return "\n".join(out) + "\n"


def _mb(n: int) -> str:
    return f"{n / 1024 / 1024:,.1f} MB"


def vacuum(conn: sqlite3.Connection, db: Path) -> str:
    """VACUUM して cache.db のファイルを縮め、前後のサイズを文字列で返す。

    行を消しただけではファイルは縮まない。SQLite は空いた領域をファイルの中に
    「空きページ」として残し、次の書き込みで使い回すため。VACUUM はファイル全体を
    書き直して空きページを取り除く。

    注意:
      - 書き直しの間は書き込みを排他ロックする。API を止めてから実行すること。
        API が書き込み中だと "database is locked" で失敗する (そのときは何も変わらない)。
      - 一時的に、今のファイルと同じくらいの空きディスクが要る。
      - 大きいファイルでは数分かかる。

    引数:
      conn: 書き込みで開いた接続。
      db: cache.db のパス (前後のファイルサイズを測るため)。
    戻り値:
      表示用の文字列 (前のサイズ・空き領域・後のサイズ)。
    """
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    free_pages = conn.execute("PRAGMA freelist_count").fetchone()[0]
    before = db.stat().st_size
    print(
        f"VACUUM 中…（{_mb(before)} のファイル全体を書き直すので、大きいと数分かかる）",
        file=sys.stderr,
        flush=True,
    )
    conn.execute("VACUUM")
    after = db.stat().st_size
    return (
        f"VACUUM しました: {_mb(before)} → {_mb(after)}"
        f"（{_mb(before - after)} 減。実行前の空き領域は {_mb(free_pages * page_size)}）\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="cache.db の文書を孤児（documents 未登録）も含めて一覧・削除する"
    )
    parser.add_argument(
        "db",
        nargs="?",
        default="data/cache.db",
        help="cache.db のパス（既定 data/cache.db）",
    )
    parser.add_argument(
        "--orphans-only",
        action="store_true",
        help="documents に未登録のものだけ表示する",
    )
    parser.add_argument("--json", action="store_true", help="JSON で出力する")
    parser.add_argument(
        "--show",
        metavar="HASH",
        help="1 文書の本文を表示する（content_hash は先頭一致でよい）。"
        "その part に何が入っていたかを確かめる用",
    )
    parser.add_argument(
        "--head",
        type=int,
        default=2000,
        help="--show で表示する先頭文字数（既定 2000。0 で全文）",
    )
    parser.add_argument(
        "--preview", type=int, default=70, help="本文プレビューの文字数（既定 70）"
    )
    parser.add_argument(
        "--restore-orphans",
        action="store_true",
        help="孤児を documents に登録し直し、UI のキャッシュ一覧に出す。"
        "既定は確認表示のみで、実際に登録するには --yes も付ける",
    )
    parser.add_argument(
        "--delete-orphans",
        action="store_true",
        help="孤児（documents 未登録）を 4 テーブルから削除する。"
        "既定は確認表示のみで、実際に消すには --yes も付ける",
    )
    parser.add_argument(
        "--relabel-api-files",
        action="store_true",
        help='種別 "api" の行のうち、/mask に file で送られた文書を種別 "file" に直す'
        "（2026-12-01 より前に記録した行。text の part の行は直さない）。"
        "既定は確認表示のみで、実際に直すには --yes も付ける",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="--restore-orphans / --delete-orphans / --relabel-api-files を実際に実行する"
        "（確認プロンプトは出さない）",
    )
    parser.add_argument(
        "--vacuum",
        action="store_true",
        help="VACUUM してファイルを縮める。単独でも使える (画面や API で消した後など)。"
        "--delete-orphans --yes と一緒なら削除の後に行う。"
        "書き込みを排他ロックするので API を止めてから実行すること。"
        "一時的に今のファイルと同じくらいの空きディスクが要る",
    )
    parser.add_argument(
        "--out",
        help="出力先ファイル（UTF-8）。省略すると標準出力"
        "（Windows のコンソールは cp932 で化けるのでファイル推奨）",
    )
    args = parser.parse_args()

    db = Path(args.db)
    if not db.exists():
        print(f"cache.db が見つかりません: {db}", file=sys.stderr)
        return 1

    if sum((args.restore_orphans, args.delete_orphans, args.relabel_api_files)) > 1:
        print(
            "--restore-orphans・--delete-orphans・--relabel-api-files は"
            "どれか 1 つだけ指定してください",
            file=sys.stderr,
        )
        return 2

    if args.vacuum and (args.restore_orphans or args.relabel_api_files or args.show):
        print(
            "--vacuum は単独か --delete-orphans と一緒に指定してください",
            file=sys.stderr,
        )
        return 2

    # 登録・削除・VACUUM するときだけ書き込みで開く（それ以外は読み取り専用＝API 稼働中でも安全）。
    # --delete-orphans を --yes 無しで付けたとき (確認表示だけ) は VACUUM もしない。
    acting = (
        args.restore_orphans or args.delete_orphans or args.relabel_api_files
    ) and args.yes
    vacuum_only = args.vacuum and not args.delete_orphans
    writing = acting or vacuum_only
    conn = (
        sqlite3.connect(str(db), timeout=30)  # 他プロセスのロック待ちを 30 秒許す
        if writing
        else sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    )
    try:
        if vacuum_only:
            text = vacuum(conn, db)
        elif args.restore_orphans:
            text = restore_orphans(conn, execute=args.yes)
        elif args.relabel_api_files:
            text = relabel_api_files(conn, execute=args.yes)
        elif args.delete_orphans:
            text = delete_orphans(conn, execute=args.yes)
            if acting:
                # 削除だけでは file が縮まない（SQLite が空き領域を再利用する）。
                if args.vacuum:
                    text += vacuum(conn, db)
                else:
                    text += (
                        "ファイルサイズは縮んでいません。縮めるなら --vacuum を"
                        "付けて実行してください（API を止めてから）。\n"
                    )
        elif args.show:
            text = show(conn, args.show, args.head)
        else:
            rows = collect(conn, args.preview)
            if args.orphans_only:
                rows = [r for r in rows if not r["registered"]]
            text = (
                json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
                if args.json
                else render(rows, str(db))
            )
    except sqlite3.OperationalError as e:
        if "locked" not in str(e):
            raise
        print(
            f"cache.db がほかのプロセスに使われていて書き込めませんでした（{e}）。"
            "API を止めてからもう一度実行してください"
            "（失敗した処理の分は変更されていません。--delete-orphans の後の VACUUM で"
            "失敗したときは、削除までは済んでいます）",
            file=sys.stderr,
        )
        return 1
    finally:
        conn.close()

    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"書き出しました: {args.out}")
    else:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
