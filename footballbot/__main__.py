"""Command line: python -m footballbot <command>"""
from __future__ import annotations

import argparse
import sys
from datetime import date

from . import config


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="footballbot", description="Football Prediction Bot (paper only)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download data by hand (football-data.co.uk, OpenLigaDB, Wikipedia)")
    f.add_argument("--no-wiki", action="store_true")
    sub.add_parser("ingest", help="rebuild the database from downloaded files")
    b = sub.add_parser("backtest", help="walk-forward backtest -> reports/backtest.md")
    b.add_argument("--div", nargs="*")
    b.add_argument("--processes", type=int)
    sub.add_parser("report", help="rebuild reports/backtest.md from the last backtest")
    p = sub.add_parser("predict", help="predict upcoming Fixtures, place Paper bets, write the brief")
    p.add_argument("--days", type=int, default=2)
    sub.add_parser("settle", help="settle Paper bets from Results")
    r = sub.add_parser("run", help="daily run: ingest, settle, predict, brief (no download unless --fetch)")
    r.add_argument("--fetch", action="store_true")
    r.add_argument("--days", type=int, default=2)
    r.add_argument("--telegram", action="store_true", help="also send highlights to Telegram")
    o = sub.add_parser("out", help="record a Key player absence")
    o.add_argument("team")
    o.add_argument("player")
    o.add_argument("--role", default="attack", choices=["attack", "midfield", "defence", "keeper"])
    o.add_argument("--importance", default="star", choices=["star", "regular"])
    o.add_argument("--until", default="")
    o.add_argument("--note", default="")
    c = sub.add_parser("back", help="remove a team-news entry (player back)")
    c.add_argument("team")
    c.add_argument("player", nargs="?")
    sub.add_parser("news", help="list active team news")
    sub.add_parser("status", help="database and paper record summary")
    sub.add_parser("telegram-setup", help="show chat ids after you message your bot")
    sub.add_parser("telegram-test", help="send a test message")
    t = sub.add_parser("teams", help="search our team names")
    t.add_argument("query")
    a = ap.parse_args(argv)

    if a.cmd == "fetch":
        from . import fetch, ingest
        fetch.fetch_football_data()
        fetch.fetch_openliga()
        ingest.ingest()
        if not a.no_wiki:
            from . import wiki
            wiki.fetch_all()
    elif a.cmd == "ingest":
        from . import ingest, wiki
        ingest.ingest()
        wiki.build_other_matches()
    elif a.cmd == "backtest":
        from . import backtest
        backtest.run(processes=a.processes, divisions=a.div)
    elif a.cmd == "report":
        import pandas as pd
        from . import backtest
        backtest.report(pd.read_csv(config.DATA / "backtest_predictions.csv"))
    elif a.cmd in ("predict", "run"):
        from . import brief, ingest, predict
        if a.cmd == "run":
            if a.fetch:
                from . import fetch
                fetch.fetch_all()
            ingest.ingest()
            predict.settle()
        preds = predict.predict(days=a.days)
        if len(preds):
            brief.write(preds)
            print(f"brief: {config.REPORTS / f'brief_{date.today():%Y-%m-%d}.md'}")
            print()
            text = brief.highlights_text(preds)
            print(text)
            if getattr(a, "telegram", False):
                from . import telegram
                telegram.send(text)
                print("telegram: sent")
    elif a.cmd == "settle":
        from . import predict
        predict.settle()
    elif a.cmd == "out":
        from . import teamnews
        _check_team(a.team)
        print("recorded:", teamnews.add(a.team, a.player, a.role, a.importance, a.until, a.note))
    elif a.cmd == "back":
        from . import teamnews
        print(f"removed {teamnews.clear(a.team, a.player)} entr(y/ies)")
    elif a.cmd == "news":
        from . import teamnews
        print(teamnews.active(date.today().isoformat()).to_string(index=False))
    elif a.cmd == "telegram-setup":
        from . import telegram
        for cid, name in telegram.find_chat_id():
            print(cid, name)
    elif a.cmd == "telegram-test":
        from . import telegram
        telegram.send("Football Prediction Bot: test message OK")
        print("sent")
    elif a.cmd == "status":
        _status()
    elif a.cmd == "teams":
        for t in _search(a.query):
            print(t)
    return 0


def _search(q: str) -> list[str]:
    from . import aliases
    teams = aliases.our_teams()
    scored = sorted(((aliases.similarity(q, t), t, c) for t, c in zip(teams["team"], teams["country"])),
                    reverse=True)
    return [f"{t} ({c})" for s, t, c in scored[:8] if s > 0.5]


def _check_team(team: str) -> None:
    from . import aliases
    names = set(aliases.our_teams()["team"])
    if team not in names:
        sugg = ", ".join(_search(team)) or "none"
        raise SystemExit(f"Unknown team '{team}'. Did you mean: {sugg}")


def _status() -> None:
    import pandas as pd
    from . import ingest, predict
    with ingest.connect() as con:
        n = pd.read_sql("select count(*) n, max(date) last from matches", con).iloc[0]
        f = pd.read_sql("select count(*) n from fixtures", con).iloc[0]
    print(f"Matches: {n['n']:,} (latest {n['last']}); upcoming Fixtures: {f['n']}")
    print("Paper:", predict.paper_summary())


if __name__ == "__main__":
    raise SystemExit(main())
