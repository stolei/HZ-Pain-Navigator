from collections import defaultdict
from statistics import mean, stdev


def pain_features(observations):
    """Summarize valid 0–48 h NRS observations using the V4 definitions."""
    scores_by_time = defaultdict(list)
    observed_scores = []
    for hour, nrs in observations:
        if 0 <= hour <= 48 and 0 <= nrs <= 10:
            scores_by_time[hour].append(nrs)
            observed_scores.append(nrs)

    hours = sorted(scores_by_time)
    scores = [mean(scores_by_time[hour]) for hour in hours]
    twa = sd = masd = None
    if len(hours) >= 2:
        areas = [(right - left) * (a + b) / 2
                 for left, right, a, b in zip(hours, hours[1:], scores, scores[1:])]
        twa = sum(areas) / (hours[-1] - hours[0])
        sd = stdev(scores)
        masd = mean(abs(b - a) for a, b in zip(scores, scores[1:]))

    return {
        "twa48": twa,
        "peak48": max(observed_scores, default=None),
        "sd48": sd,
        "masd48": masd,
        "nge448": sum(score >= 4 for score in observed_scores),
    }, hours, scores


def classify_phenotype(features, cluster):
    values = [features[key] for key in cluster["features"]]
    if any(value is None for value in values):
        return None
    scaled = [(v - mu) / sd for v, mu, sd in zip(
        values, cluster["mean"], cluster["sd"], strict=True,
    )]
    distances = [
        sum((v - c) ** 2 for v, c in zip(scaled, center, strict=True))
        for center in cluster["centers"]
    ]
    return min(range(len(distances)), key=distances.__getitem__)


def peak_stratum(peak):
    if peak is None:
        return None
    if peak <= 3:
        return 0
    return 1 if peak <= 5 else 2
