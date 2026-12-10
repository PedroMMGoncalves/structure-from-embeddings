import pickle

from structure_from_embeddings.base.errors import (
    Cancelled,
    ConfigError,
    DataError,
    MissingDependencyError,
    ResourceError,
    SFEError,
)


def test_each_error_class_carries_its_exit_code() -> None:
    assert (SFEError.exit_code, ConfigError.exit_code, DataError.exit_code) == (1, 2, 3)
    assert (ResourceError.exit_code, Cancelled.exit_code) == (4, 5)
    assert all(issubclass(kind, SFEError) for kind in (ConfigError, DataError, ResourceError, Cancelled))
    # a missing optional package is a configuration error
    assert issubclass(MissingDependencyError, ConfigError)
    assert MissingDependencyError("torch", "nn", "the net model").exit_code == 2


def test_missing_dependency_error_names_the_extra_and_survives_pickling() -> None:
    error = MissingDependencyError("torch", "nn", "the net model")
    message = 'the net model needs the optional package torch: pip install "structure-from-embeddings[nn]"'
    assert str(error) == message
    assert (error.module, error.extra, error.feature) == ("torch", "nn", "the net model")
    # joblib returns a worker's exception to the parent process by pickling it
    again = pickle.loads(pickle.dumps(error))
    assert type(again) is MissingDependencyError
    assert str(again) == message
    assert (again.module, again.extra, again.feature) == ("torch", "nn", "the net model")
