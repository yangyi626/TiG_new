from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


USER_AGENT = "TiG-New-OpenDota-Fetcher/1.0"


def request_json(url: str, timeout: int, retries: int, sleep_seconds: float) -> Any:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(sleep_seconds * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_error}")


def build_url(base_url: str, path: str, params: dict[str, Any] | None = None) -> str:
    url = base_url.rstrip("/") + "/" + path.lstrip("/")
    if params:
        url += "?" + urllib.parse.urlencode(params)
    return url


def fetch_pro_match_candidates(
    *,
    base_url: str,
    target_candidates: int,
    min_duration: int,
    max_duration: int,
    exclude_match_ids: set[int],
    timeout: int,
    retries: int,
    sleep_seconds: float,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen: set[int] = set()
    less_than_match_id: int | None = None

    while len(candidates) < target_candidates:
        params = {}
        if less_than_match_id is not None:
            params["less_than_match_id"] = less_than_match_id
        rows = request_json(
            build_url(base_url, "/api/proMatches", params),
            timeout=timeout,
            retries=retries,
            sleep_seconds=sleep_seconds,
        )
        if not isinstance(rows, list) or not rows:
            break

        min_match_id_this_page: int | None = None
        for row in rows:
            try:
                match_id = int(row["match_id"])
                duration = int(row.get("duration") or 0)
            except (KeyError, TypeError, ValueError):
                continue
            min_match_id_this_page = match_id if min_match_id_this_page is None else min(min_match_id_this_page, match_id)
            if match_id in seen:
                continue
            seen.add(match_id)
            if match_id in exclude_match_ids:
                continue
            if min_duration <= duration <= max_duration:
                candidates.append(row)
                if len(candidates) >= target_candidates:
                    break

        if min_match_id_this_page is None:
            break
        next_less_than = min_match_id_this_page
        if less_than_match_id is not None and next_less_than >= less_than_match_id:
            break
        less_than_match_id = next_less_than
        time.sleep(sleep_seconds)

    return candidates


def is_usable_match(
    match: dict[str, Any],
    min_teamfights: int,
    require_objectives: bool,
    min_objectives: int,
) -> tuple[bool, str]:
    if "error" in match:
        return False, str(match["error"])
    if not isinstance(match.get("players"), list) or len(match["players"]) < 10:
        return False, "missing_or_incomplete_players"
    if "radiant_win" not in match:
        return False, "missing_radiant_win"
    teamfights = match.get("teamfights")
    if not isinstance(teamfights, list) or len(teamfights) < min_teamfights:
        return False, "too_few_teamfights"
    objectives = match.get("objectives")
    if require_objectives and (not isinstance(objectives, list) or not objectives):
        return False, "missing_objectives"
    if min_objectives > 0 and (not isinstance(objectives, list) or len(objectives) < min_objectives):
        return False, "too_few_objectives"
    return True, "ok"


def manifest_row(match: dict[str, Any], raw_path: Path, base_url: str) -> dict[str, Any]:
    match_id = int(match["match_id"])
    objectives = match.get("objectives") if isinstance(match.get("objectives"), list) else []
    teamfights = match.get("teamfights") if isinstance(match.get("teamfights"), list) else []
    return {
        "match_id": match_id,
        "source": "opendota",
        "source_url": build_url(base_url, f"/api/matches/{match_id}"),
        "raw_path": str(raw_path),
        "duration": int(match.get("duration") or 0),
        "start_time": int(match.get("start_time") or 0),
        "radiant_win": bool(match.get("radiant_win")),
        "version": match.get("version"),
        "patch": match.get("patch"),
        "num_teamfights": len(teamfights),
        "num_objectives": len(objectives),
        "radiant_score": match.get("radiant_score"),
        "dire_score": match.get("dire_score"),
        "radiant_name": match.get("radiant_name"),
        "dire_name": match.get("dire_name"),
        "leagueid": match.get("leagueid"),
        "league_name": match.get("league_name"),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_splits(output_dir: Path, rows: list[dict[str, Any]], seed: int, train_ratio: float, val_ratio: float) -> dict[str, int]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    splits = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }
    for name, split_rows in splits.items():
        write_jsonl(output_dir / "splits" / f"{name}.jsonl", split_rows)
        with (output_dir / "splits" / f"{name}_ids.txt").open("w", encoding="utf-8") as f:
            for row in split_rows:
                f.write(f"{row['match_id']}\n")
    return {name: len(split_rows) for name, split_rows in splits.items()}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def fetch_and_validate_match(
    *,
    candidate: dict[str, Any],
    raw_dir: Path,
    base_url: str,
    min_teamfights: int,
    require_objectives: bool,
    min_objectives: int,
    timeout: int,
    retries: int,
    sleep_seconds: float,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    match_id = int(candidate["match_id"])
    raw_path = raw_dir / f"{match_id}.json"
    try:
        if raw_path.exists():
            match = json.loads(raw_path.read_text(encoding="utf-8"))
        else:
            match = request_json(
                build_url(base_url, f"/api/matches/{match_id}"),
                timeout=timeout,
                retries=retries,
                sleep_seconds=sleep_seconds,
            )
            raw_path.write_text(json.dumps(match, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        ok, reason = is_usable_match(match, min_teamfights, require_objectives, min_objectives)
        if not ok:
            return None, {"match_id": match_id, "reason": reason}
        return manifest_row(match, raw_path, base_url), None
    except Exception as exc:
        return None, {"match_id": match_id, "reason": repr(exc)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze parsed OpenDota pro match data for TiG-style experiments.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--base_url", default="https://api.opendota.com")
    parser.add_argument("--target_matches", type=int, default=200)
    parser.add_argument("--candidate_multiplier", type=int, default=4)
    parser.add_argument("--min_duration", type=int, default=900)
    parser.add_argument("--max_duration", type=int, default=4200)
    parser.add_argument("--min_teamfights", type=int, default=1)
    parser.add_argument("--require_objectives", action="store_true")
    parser.add_argument("--min_objectives", type=int, default=0)
    parser.add_argument("--sleep_seconds", type=float, default=1.0)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--reuse_candidates", action="store_true")
    parser.add_argument("--exclude_match_ids_file", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    raw_dir = output_dir / "raw_matches"
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise FileExistsError(f"{output_dir} is not empty. Pass --force to append/reuse cached files.")
    raw_dir.mkdir(parents=True, exist_ok=True)
    exclude_match_ids: set[int] = set()
    if args.exclude_match_ids_file is not None and args.exclude_match_ids_file.exists():
        with args.exclude_match_ids_file.open(encoding="utf-8") as f:
            for line in f:
                value = line.strip()
                if value:
                    exclude_match_ids.add(int(value))

    target_candidates = max(args.target_matches, args.target_matches * args.candidate_multiplier)
    candidate_path = output_dir / "candidate_matches.jsonl"
    if args.reuse_candidates and candidate_path.exists():
        candidates = read_jsonl(candidate_path)
    else:
        candidates = fetch_pro_match_candidates(
            base_url=args.base_url,
            target_candidates=target_candidates,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            exclude_match_ids=exclude_match_ids,
            timeout=args.timeout,
            retries=args.retries,
            sleep_seconds=args.sleep_seconds,
        )
        write_jsonl(candidate_path, candidates)

    manifest: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    if args.num_workers <= 1:
        for idx, candidate in enumerate(candidates, start=1):
            if len(manifest) >= args.target_matches:
                break
            row, failure = fetch_and_validate_match(
                candidate=candidate,
                raw_dir=raw_dir,
                base_url=args.base_url,
                min_teamfights=args.min_teamfights,
                require_objectives=args.require_objectives,
                min_objectives=args.min_objectives,
                timeout=args.timeout,
                retries=args.retries,
                sleep_seconds=args.sleep_seconds,
            )
            if failure is not None:
                failures.append(failure)
                continue
            if row is not None:
                manifest.append(row)
                print(f"[{len(manifest)}/{args.target_matches}] kept match {row['match_id']} ({idx}/{len(candidates)} candidates)")
                time.sleep(args.sleep_seconds)
    else:
        pool = ThreadPoolExecutor(max_workers=args.num_workers)
        future_to_idx = {}
        next_idx = 0

        def submit_next() -> bool:
            nonlocal next_idx
            if next_idx >= len(candidates):
                return False
            idx = next_idx + 1
            candidate = candidates[next_idx]
            next_idx += 1
            future = pool.submit(
                fetch_and_validate_match,
                candidate=candidate,
                raw_dir=raw_dir,
                base_url=args.base_url,
                min_teamfights=args.min_teamfights,
                require_objectives=args.require_objectives,
                min_objectives=args.min_objectives,
                timeout=args.timeout,
                retries=args.retries,
                sleep_seconds=args.sleep_seconds,
            )
            future_to_idx[future] = idx
            return True

        for _ in range(min(args.num_workers, len(candidates))):
            submit_next()

        try:
            while future_to_idx and len(manifest) < args.target_matches:
                for future in as_completed(list(future_to_idx), timeout=None):
                    idx = future_to_idx.pop(future)
                    break
                row, failure = future.result()
                if failure is not None:
                    failures.append(failure)
                elif row is not None and len(manifest) < args.target_matches:
                    manifest.append(row)
                    print(f"[{len(manifest)}/{args.target_matches}] kept match {row['match_id']} ({idx}/{len(candidates)} candidates)")
                if len(manifest) < args.target_matches:
                    submit_next()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    write_jsonl(output_dir / "manifest.jsonl", manifest)
    write_jsonl(output_dir / "failed.jsonl", failures)
    split_counts = write_splits(output_dir, manifest, args.seed, args.train_ratio, args.val_ratio)
    summary = {
        "source": "OpenDota API",
        "base_url": args.base_url,
        "target_matches": args.target_matches,
        "num_candidates": len(candidates),
        "num_excluded_match_ids": len(exclude_match_ids),
        "num_matches": len(manifest),
        "num_failures": len(failures),
        "split_counts": split_counts,
        "filters": {
            "min_duration": args.min_duration,
            "max_duration": args.max_duration,
            "min_teamfights": args.min_teamfights,
            "min_objectives": args.min_objectives,
            "require_objectives": args.require_objectives,
        },
        "seed": args.seed,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
