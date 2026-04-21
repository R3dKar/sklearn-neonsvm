import pytest
import skl2neonsvm
from itertools import product
from sklearn.datasets import make_classification, make_regression
from sklearn.svm import SVC, NuSVC, LinearSVC, SVR, NuSVR, LinearSVR, OneClassSVM
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier, LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeRegressor
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, BaggingClassifier
from sklearn.utils.validation import NotFittedError
import yaml

@pytest.fixture(params=['binary', 'multiclass'])
def classification_dataset(request):
    n_classes = {
        'binary': 2,
        'multiclass': 5,
    }.get(request.param)

    return make_classification(n_samples=2001, n_features=41, n_informative=5, n_classes=n_classes, random_state=42)

@pytest.fixture
def regression_dataset():
    return make_regression(n_samples=2001, n_features=41, random_state=42)

KERNELS = [
    'linear',
    'poly',
    'rbf',
    'sigmoid',
]

@pytest.mark.parametrize('kernel, classifier', product(KERNELS, [
    SVC,
    NuSVC,
    OneClassSVM,
]))
def test_classification_with_kernel(classification_dataset, kernel, classifier):
    X, y = classification_dataset
    model = classifier(kernel=kernel).fit(X, y)

    data = skl2neonsvm.to_neonsvm(model, with_checks=True)

    assert len(data) > 0
    assert yaml.parse(data) is not None

def test_classification_linearsvc(classification_dataset):
    X, y = classification_dataset
    model = LinearSVC().fit(X, y)

    data = skl2neonsvm.to_neonsvm(model, with_checks=True)

    assert len(data) > 0
    assert yaml.parse(data) is not None

@pytest.mark.parametrize('kernel, regressor', product(KERNELS,[
    SVR,
    NuSVR,
]))
def test_regression_with_kernel(regression_dataset, kernel, regressor):
    X, y = regression_dataset
    model = regressor(kernel=kernel).fit(X, y)

    data = skl2neonsvm.to_neonsvm(model, with_checks=True)

    assert len(data) > 0
    assert yaml.parse(data) is not None

def test_regression_linearsvr(regression_dataset):
    X, y = regression_dataset
    model = LinearSVR().fit(X, y)

    data = skl2neonsvm.to_neonsvm(model, with_checks=True)

    assert len(data) > 0
    assert yaml.parse(data) is not None

@pytest.mark.parametrize('estimator', [
    SVC,
    NuSVC,
    LinearSVC,
    OneClassSVM,
    SVR,
    NuSVR,
    LinearSVR,
])
def test_not_fitted(estimator):
    model = estimator()

    with pytest.raises(NotFittedError):
        skl2neonsvm.to_neonsvm(model, with_checks=True)

@pytest.mark.parametrize('classifier', [
    SVC,
    NuSVC,
])
def test_break_ties(classification_dataset, classifier):
    X, y = classification_dataset
    model = classifier(break_ties=True).fit(X, y)

    with pytest.raises(ValueError):
        skl2neonsvm.to_neonsvm(model, with_checks=True)

def test_multiclass_crammer_singer(classification_dataset):
    X, y = classification_dataset
    model = LinearSVC(multi_class='crammer_singer').fit(X, y)

    with pytest.raises(ValueError):
        skl2neonsvm.to_neonsvm(model, with_checks=True)

@pytest.mark.parametrize('classifier', [
    LogisticRegression, 
    RidgeClassifier, 
    SGDClassifier,
    DecisionTreeClassifier,
    RandomForestClassifier, 
    ExtraTreesClassifier, 
    BaggingClassifier, 
])
def test_wrong_classifier(classification_dataset, classifier):
    X, y = classification_dataset
    model = classifier().fit(X, y)

    with pytest.raises(TypeError):
        skl2neonsvm.to_neonsvm(model, with_checks=True)

@pytest.mark.parametrize('regressor', [
    LinearRegression, 
    Ridge, 
    Lasso, 
    ElasticNet, 
    SGDRegressor,
    DecisionTreeRegressor,
    ExtraTreeRegressor,
])
def test_wrong_regressor(regression_dataset, regressor):
    X, y = regression_dataset
    model = regressor().fit(X, y)

    with pytest.raises(TypeError):
        skl2neonsvm.to_neonsvm(model, with_checks=True)

@pytest.mark.parametrize('thing', [
    None,
    123,
    1.33333,
    '456',
    [1, 22, 834],
    {'foo': 123, 'bar': 321},
    {4, 2, 9, 0, '123'},
])
def test_wrong_thing(thing):
    with pytest.raises(TypeError):
        skl2neonsvm.to_neonsvm(thing, with_checks=True)
