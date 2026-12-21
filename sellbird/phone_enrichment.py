"""Deferred Reef Justdial phone enrichment with persistent global quotas."""

import argparse
import asyncio
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

from sellbird.paths import PROJECT_ROOT
from sellbird.state import StateManager

API = "https://api.reefapi.com"
HOURLY_LIMIT = 25
DAILY_LIMIT = 500
RUN_LIMIT = 5
MAX_ATTEMPTS = 5


def now_utc():
    return datetime.now(timezone.utc)


def stamp(value=None):
    return (value or now_utc()).isoformat(timespec="seconds")


def connect(db_path):
    db = sqlite3.connect(db_path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout=30000")
    return db


def init_tables(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS phone_enrichment_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id TEXT NOT NULL UNIQUE,
            business_id TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            attempts INTEGER NOT NULL DEFAULT 0,
            next_attempt_at TEXT NOT NULL,
            last_attempt_at TEXT,
            last_error TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_phone_queue_ready
        ON phone_enrichment_queue(status, next_attempt_at);

        CREATE TABLE IF NOT EXISTS phone_enrichment_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id TEXT NOT NULL,
            attempted_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'reserved',
            credits REAL DEFAULT 0,
            error TEXT DEFAULT ''
        );

        CREATE INDEX IF NOT EXISTS idx_phone_calls_time
        ON phone_enrichment_calls(attempted_at);
    """)
    db.commit()


def enqueue_phone_lookup(db_path, company_id, business_id):
    """Called by discovery; never makes an API request."""
    business_id = str(business_id or "").strip()
    if not company_id or not business_id:
        return

    now = stamp()
    db = connect(db_path)
    try:
        init_tables(db)
        db.execute("""
            INSERT OR IGNORE INTO phone_enrichment_queue
            (company_id, business_id, status, attempts, next_attempt_at,
             created_at, updated_at)
        SELECT ?, ?, 'pending', 0, ?, ?, ?
        FROM companies
        WHERE id=? AND COALESCE(phone, '')=''
        """, (company_id, business_id, now, now, now, company_id))
        db.commit()
    finally:
        db.close()


def reserve_next(db_path):
    """Atomically enforce quotas, reserve a queue row and count the API attempt."""
    db = connect(db_path)
    try:
        db.execute("BEGIN IMMEDIATE")
        now = now_utc()
        now_s = stamp(now)
        hour_start = stamp(now - timedelta(hours=1))
        day_start = stamp(now.replace(hour=0, minute=0, second=0, microsecond=0))

        # Recover jobs abandoned by a crashed worker.
        stale = stamp(now - timedelta(minutes=20))
        db.execute("""
            UPDATE phone_enrichment_queue
            SET status='pending', next_attempt_at=?, updated_at=?
            WHERE status='processing' AND last_attempt_at < ?
        """, (now_s, now_s, stale))

        hourly = db.execute("""
            SELECT COUNT(*) FROM phone_enrichment_calls
            WHERE attempted_at >= ?
        """, (hour_start,)).fetchone()[0]

        daily = db.execute("""
            SELECT COUNT(*) FROM phone_enrichment_calls
            WHERE attempted_at >= ?
        """, (day_start,)).fetchone()[0]

        if hourly >= HOURLY_LIMIT or daily >= DAILY_LIMIT:
            db.commit()
            return None, f"quota reached: {hourly}/{HOURLY_LIMIT} hourly, {daily}/{DAILY_LIMIT} daily"

        # A company may have acquired a phone after it was queued.
        # Skip it without spending a lookup.
        db.execute("""
            UPDATE phone_enrichment_queue
            SET status='skipped', updated_at=?
            WHERE status='pending'
              AND company_id IN (
                  SELECT id FROM companies WHERE COALESCE(phone, '') <> ''
              )
        """, (now_s,))

        item = db.execute("""
            SELECT q.id, q.company_id, q.business_id, q.attempts
            FROM phone_enrichment_queue q
            JOIN companies c ON c.id=q.company_id
            WHERE q.status='pending'
              AND q.next_attempt_at <= ?
              AND q.attempts < ?
              AND COALESCE(c.phone, '')=''
            ORDER BY q.id
            LIMIT 1
        """, (now_s, MAX_ATTEMPTS)).fetchone()

        if not item:
            db.commit()
            return None, "no eligible queued records"

        db.execute("""
            UPDATE phone_enrichment_queue
            SET status='processing', attempts=attempts+1,
                last_attempt_at=?, updated_at=?
            WHERE id=?
        """, (now_s, now_s, item["id"]))

        cur = db.execute("""
            INSERT INTO phone_enrichment_calls
            (company_id, attempted_at, status)
            VALUES (?, ?, 'reserved')
        """, (item["company_id"], now_s))
        call_id = cur.lastrowid
        db.commit()

        return {
            "queue_id": item["id"],
            "company_id": item["company_id"],
            "business_id": item["business_id"],
            "attempt": item["attempts"] + 1,
            "call_id": call_id,
        }, "reserved"
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def merge_phone(db_path, company_id, numbers):
    db = connect(db_path)
    try:
        row = db.execute(
            "SELECT phone FROM companies WHERE id=?", (company_id,)
        ).fetchone()
        if not row:
            return

        existing = [x.strip() for x in (row["phone"] or "").split(",") if x.strip()]
        seen = {"".join(c for c in x if c.isdigit()) for x in existing}
        merged = list(existing)

        for number in numbers:
            number = str(number).strip()
            digits = "".join(c for c in number if c.isdigit())
            if digits and digits not in seen:
                seen.add(digits)
                merged.append(number)

        if merged:
            db.execute("""
                UPDATE companies SET phone=?, updated_at=CURRENT_TIMESTAMP
                WHERE id=?
            """, (", ".join(merged), company_id))
        db.commit()
    finally:
        db.close()


def finish(db_path, job, status, error="", credits=0):
    db = connect(db_path)
    try:
        now = now_utc()
        if status == "retry":
            delay = min(60 * (2 ** max(0, job["attempt"] - 1)), 360)
            next_time = stamp(now + timedelta(minutes=delay))
            queue_status = "pending" if job["attempt"] < MAX_ATTEMPTS else "failed"
        else:
            next_time = stamp(now)
            queue_status = status

        db.execute("""
            UPDATE phone_enrichment_queue
            SET status=?, next_attempt_at=?, last_error=?, updated_at=?
            WHERE id=?
        """, (queue_status, next_time, error[:500], stamp(now), job["queue_id"]))

        db.execute("""
            UPDATE phone_enrichment_calls
            SET status=?, credits=?, error=?
            WHERE id=?
        """, ("success" if status in ("done", "no_number") else "failed",
              credits, error[:500], job["call_id"]))
        db.commit()
    finally:
        db.close()


async def lookup(client, api_key, business_id):
    response = await client.post(
        f"{API}/justdial/v1/phone",
        headers={
            "x-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        json={"business": business_id},
    )
    response.raise_for_status()
    payload = response.json()

    if not isinstance(payload, dict) or payload.get("ok") is not True:
        raise RuntimeError("ReefAPI returned an unsuccessful response")

    from sellbird.collectors.discover import ReefJustdial

    data = payload.get("data") or {}
    numbers = ReefJustdial._phones(data)
    meta = payload.get("meta") or {}
    credits = meta.get("charged_credits", 2)

    try:
        credits = float(credits)
    except (TypeError, ValueError):
        credits = 2.0

    return numbers, credits


async def run(limit=RUN_LIMIT, dry_run=False):
    db_path = str(StateManager().db_path)
    load_dotenv(dotenv_path=Path(PROJECT_ROOT) / ".env")
    api_key = os.getenv("REEF_API_KEY", "").strip()

    db = connect(db_path)
    init_tables(db)

    # No API calls in dry-run mode.
    queued = db.execute("""
        SELECT COUNT(*) FROM phone_enrichment_queue
        WHERE status='pending'
    """).fetchone()[0]
    done = db.execute("""
        SELECT COUNT(*) FROM phone_enrichment_queue
        WHERE status='done'
    """).fetchone()[0]
    failed = db.execute("""
        SELECT COUNT(*) FROM phone_enrichment_queue
        WHERE status='failed'
    """).fetchone()[0]
    db.close()

    now = now_utc()
    db = connect(db_path)
    hourly = db.execute(
        "SELECT COUNT(*) FROM phone_enrichment_calls WHERE attempted_at >= ?",
        (stamp(now - timedelta(hours=1)),)
    ).fetchone()[0]
    daily = db.execute(
        "SELECT COUNT(*) FROM phone_enrichment_calls WHERE attempted_at >= ?",
        (stamp(now.replace(hour=0, minute=0, second=0, microsecond=0)),)
    ).fetchone()[0]
    db.close()

    print(f"Queue pending={queued} done={done} failed={failed}")
    print(f"API usage: {hourly}/{HOURLY_LIMIT} hourly; {daily}/{DAILY_LIMIT} daily")

    if dry_run:
        print("DRY RUN: no API requests made.")
        return

    if not api_key:
        print("REEF_API_KEY is missing. No API requests made.")
        return

    processed = 0
    async with httpx.AsyncClient(timeout=httpx.Timeout(30)) as client:
        while processed < min(max(1, limit), RUN_LIMIT):
            job, message = reserve_next(db_path)
            if not job:
                print(message)
                break

            processed += 1
            print(f"Processing queued record {processed}/{limit}: {job['company_id']}")

            try:
                numbers, credits = await lookup(client, api_key, job["business_id"])
                if numbers:
                    merge_phone(db_path, job["company_id"], numbers)
                    finish(db_path, job, "done", credits=credits)
                    print(f"  Phone number(s) retrieved: {len(numbers)}")
                else:
                    finish(db_path, job, "no_number", credits=credits)
                    print("  Lookup completed; no phone number returned.")
            except Exception as exc:
                finish(db_path, job, "retry", error=str(exc))
                print(f"  Lookup failed; queued for retry: {type(exc).__name__}")

    print(f"Worker finished. API attempts this run: {processed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=RUN_LIMIT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.limit, args.dry_run))


if __name__ == "__main__":
    main()
