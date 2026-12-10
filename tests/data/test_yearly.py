from structure_from_embeddings.data.embeddings import ALPHAEARTH_COLUMNS, TESSERA_COLUMNS
from structure_from_embeddings.data.yearly import YEARLY_BANDS, year_columns


def test_year_columns_name_every_embedding_band_of_one_year() -> None:
    assert (*ALPHAEARTH_COLUMNS, *TESSERA_COLUMNS) == YEARLY_BANDS
    columns = year_columns(2019)
    assert columns[0] == "y2019_ae_00" and columns[-1] == "y2019_te_127"
    assert len(columns) == len(YEARLY_BANDS) == 192
