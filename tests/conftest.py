"""Fixtures sintéticos para la suite de limpieza."""

from __future__ import annotations

import pandas as pd
import pytest


def _base_row(**overrides):
    row = {
        "id": 1,
        "name": "Depto Palermo",
        "neighbourhood_cleansed": "palermo",
        "room_type": "Entire home/apt",
        "price": "$1,200.00",
        "minimum_nights": 2,
        "maximum_nights": 30,
        "number_of_reviews": 4,
        "review_scores_rating": 4.8,
        "availability_365": 100,
        "host_is_superhost": "t",
        "accommodates": 3,
        "bedrooms": 1,
        "bathrooms": 1.0,
    }
    row.update(overrides)
    return row


@pytest.fixture
def sample_listings() -> pd.DataFrame:
    rows = [
        _base_row(id=1, price="$1,200.00", neighbourhood_cleansed="PALERMO"),
        _base_row(
            id=2,
            price="$1.200,00",
            neighbourhood_cleansed=" villa del parque ",
            room_type="Private room",
            host_is_superhost="f",
            review_scores_rating=None,
            number_of_reviews=0,
            bedrooms=None,
        ),
        _base_row(
            id=3,
            price="$85.50",
            neighbourhood_cleansed="La Boca",
            room_type="Private room",
            bathrooms=None,
            accommodates=None,
        ),
        _base_row(
            id=4,
            price="$2,500.00",
            neighbourhood_cleansed="Recoleta",
            room_type="Entire home/apt",
        ),
        _base_row(
            id=5,
            price="no-disponible",
            neighbourhood_cleansed="Belgrano",
        ),
        _base_row(
            id=6,
            price="$0.00",
            neighbourhood_cleansed="Belgrano",
        ),
        _base_row(
            id=1,
            price="$1,200.00",
            neighbourhood_cleansed="PALERMO",
        ),
        _base_row(
            id=7,
            price="$900.00",
            neighbourhood_cleansed="Villa O'Higgins",
            room_type="Shared room",
            host_is_superhost="maybe",
        ),
    ]
    # Varias filas extra para IQR y qcut con empates
    for i in range(8, 28):
        room = "Entire home/apt" if i % 2 == 0 else "Private room"
        price = "$100.00" if i < 20 else "$110.00"
        rows.append(
            _base_row(
                id=i,
                price=price,
                room_type=room,
                neighbourhood_cleansed="Almagro" if i % 3 else "ALMAGRO",
                review_scores_rating=4.2 if i % 4 else None,
                number_of_reviews=0 if i % 4 == 0 else 3,
            )
        )
    return pd.DataFrame(rows)
