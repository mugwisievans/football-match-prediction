# Glossary — Football Prediction Bot

**Division**
One league tier in one country (e.g. England Championship, Germany 2. Bundesliga). The unit of coverage.
_Avoid_: league (ambiguous between a division and its country's whole pyramid)

**Competition**
Any tournament a team plays in: a Division, a domestic cup, or a European competition (Champions League, Europa League, Conference League). Fixtures from every Competition count towards a team's Freshness.

**Covered division**
A Division the bot predicts. A Division is covered only when free sources give both its historical results and its upcoming fixtures.

**Tier**
How deep the bot's analysis of a Covered division goes. Tier A has xG and Key-player data on top of everything in Tier B. Tier B has only results, shots, odds and Freshness. Every Prediction states its Tier.

**Favourite team**
A team whose Predictions always go out on Telegram, whatever the odds. Currently Barcelona.

**Fixture**
A scheduled Match that has not been played yet.

**Match**
One game between a home team and an away team. It has a Result once played.

**Prediction**
The bot's probabilities for one Fixture, published before kickoff: 1X2 (home win / draw / away win), the most likely scorelines, over/under 2.5 goals, and both teams to score.

**Freshness**
How rested a team is going into a Fixture: days since its last Match and how many Matches it has played recently in any Competition (e.g. a midweek European game followed by a weekend league game).

**Key player**
A player whose absence measurably changes a team's expected strength.

**Matchday brief**
The Markdown report of every Prediction for an upcoming set of Fixtures. A short version goes out on Telegram.

**Paper bet**
A pretend stake placed on a Prediction at real bookmaker odds, recorded to measure whether the bot would make money. No real money is involved.
_Avoid_: bet, tip (unless real money is meant)

**Edge**
How far the bot's probability exceeds the bookmaker's: model probability × decimal odds − 1. A Paper bet needs an Edge of at least 5%.

**Value pick**
A Prediction outcome with enough Edge to earn a Paper bet.

**Success gate**
The bar the bot must clear before real money is discussed: it beats naive baselines, its probabilities come close to Closing odds, and its Paper bets show a positive return over at least 300 bets.

**Tipster**
An outside site or person that publishes its own match tips (e.g. predictz, soccervista). A Tipster's tips are a benchmark scored beside our Predictions, never an input to them.
_Avoid_: source (a Tipster can also be a data source, but only for raw results or stats)

**Closing odds**
The bookmaker odds just before kickoff. These are the market's best estimate, and the benchmark the bot has to beat before real money is considered.
