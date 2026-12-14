"""Fold-local features copied behavior-for-behavior from experiment 17 REF."""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import OneHotEncoder


@dataclass(frozen=True, slots=True)
class FeaturePair:
    train: csr_matrix
    validation: csr_matrix


@dataclass(frozen=True, slots=True)
class FoldFeatures:
    branches: tuple[FeaturePair, FeaturePair, FeaturePair]
    metadata: FeaturePair


def title_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2,
                           sublinear_tf=True, stop_words="english")


def parse_authors(text: str) -> list[str]:
    if not text:
        return []
    if ";" in text:
        parts = text.split(";")
    elif " and " in text.lower():
        parts = re.split(r"\band\b", text, flags=re.IGNORECASE)
    else:
        parts = text.split(",")
    return [part.strip().lower() for part in parts if len(part.strip()) > 2]


def year_features(frame: pd.DataFrame) -> NDArray[np.float32]:
    year = frame["year"].values.astype(int)
    bins = np.zeros((len(frame), 4), dtype=np.float32)
    bins[:, 0] = ((year >= 2016) & (year <= 2018)).astype(float)
    bins[:, 1] = ((year >= 2019) & (year <= 2021)).astype(float)
    bins[:, 2] = ((year >= 2022) & (year <= 2024)).astype(float)
    bins[:, 3] = (year >= 2025).astype(float)
    bins[bins.sum(axis=1) == 0, 0] = 1.0
    decay = np.exp(-np.clip(2026 - year, 0, None) / 3.0).reshape(-1, 1)
    return np.hstack([bins, decay]).astype(np.float32)


def author_features(train: pd.DataFrame, validation: pd.DataFrame) -> tuple[NDArray, NDArray]:
    global_worth, global_gain = train["worth"].mean(), train["gain"].mean()
    stats = {}
    for row in train.itertuples():
        for author in parse_authors(row.authors):
            stats.setdefault(author, [0, 0.0, 0.0])
            stats[author][0] += 1
            stats[author][1] += row.worth
            stats[author][2] += row.gain

    def transform(frame: pd.DataFrame) -> NDArray[np.float32]:
        result = np.zeros((len(frame), 2), dtype=np.float32)
        for index, row in enumerate(frame.itertuples()):
            worth_values, gain_values = [], []
            for author in parse_authors(row.authors):
                if author in stats and stats[author][0] >= 2:
                    count, worth, gain = stats[author]
                    worth_values.append((worth + 12.0 * global_worth) / (count + 12.0))
                    gain_values.append((gain + 12.0 * global_gain) / (count + 12.0))
                else:
                    worth_values.append(global_worth)
                    gain_values.append(global_gain)
            result[index, 0] = np.mean(worth_values) if worth_values else global_worth
            result[index, 1] = np.mean(gain_values) if gain_values else global_gain
        return result

    return transform(train), transform(validation)


def build_features(frames: tuple[pd.DataFrame, pd.DataFrame],
                   embeddings: tuple[FeaturePair, FeaturePair]) -> FoldFeatures:
    train, validation = frames
    encoder = OneHotEncoder(handle_unknown="ignore")
    categories = FeaturePair(encoder.fit_transform(train[["venue"]]),
                             encoder.transform(validation[["venue"]]))
    years = [((frame["year"].values - 2016) / 10.0).reshape(-1, 1)
             for frame in frames]
    authors = author_features(train, validation)
    vectorizer = title_vectorizer()
    title = FeaturePair(vectorizer.fit_transform(train["title"]),
                        vectorizer.transform(validation["title"]))
    probe = RidgeCV(alphas=np.logspace(0, 2.5, 20)).fit(title.train, train["gain"])
    probe_train = np.asarray(probe.predict(title.train)).ravel()
    probe_validation = np.asarray(probe.predict(title.validation)).ravel()
    mean, std = float(probe_train.mean()), float(probe_train.std() + 1e-6)
    gain_mean = float(train["gain"].mean())
    interactions = [(((prediction - mean) / std) * (author[:, 1] - gain_mean)).reshape(-1, 1)
                    for prediction, author in zip((probe_train, probe_validation), authors)]
    metadata = []
    for frame, category, year, author, interaction in zip(
            frames, (categories.train, categories.validation), years, authors, interactions):
        base = hstack([category, csr_matrix(year), csr_matrix(author),
                       csr_matrix(year_features(frame)), csr_matrix(interaction)]).tocsr()
        venue_year = csr_matrix(category.multiply(year)).tocsr()
        metadata.append(hstack([base, venue_year]).tocsr())
    pairs = tuple(FeaturePair(hstack([csr_matrix(pair.train), metadata[0]]).tocsr(),
                              hstack([csr_matrix(pair.validation), metadata[1]]).tocsr())
                  for pair in (title, *embeddings))
    return FoldFeatures((pairs[0], pairs[1], pairs[2]), FeaturePair(*metadata))
