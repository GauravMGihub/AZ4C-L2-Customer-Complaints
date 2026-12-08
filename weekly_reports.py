"""Print the weekly top-3 negative complaint reports for every week in data/reviews.csv."""
from __future__ import annotations

from datetime import date, timedelta

from reviews import load_reviews, weekly_report


def main() -> None:
    rows = load_reviews()
    if not rows:
        print("No reviews found.")
        return

    first_day = date.fromisoformat(min(r["date"] for r in rows))
    last_day = date.fromisoformat(max(r["date"] for r in rows))

    # Align to Monday of the first week
    week_start = first_day - timedelta(days=first_day.weekday())
    while week_start <= last_day:
        start_str = week_start.isoformat()
        end_str = (week_start + timedelta(days=6)).isoformat()
        report = weekly_report(rows, start_str)
        print(f"=== Week {start_str} to {end_str} ===")
        if not report:
            print("  No negative complaint themes recorded.")
        for rank, item in enumerate(report, 1):
            print(f"  {rank}. {item['theme']} ({item['count']} reviews)")
            print(f"     Example: {item['example']}")
        print()
        week_start += timedelta(weeks=1)


if __name__ == "__main__":
    main()
