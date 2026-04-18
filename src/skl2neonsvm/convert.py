from sklearn.svm import SVC, NuSVC, LinearSVC, SVR, NuSVR, LinearSVR, OneClassSVM
from sklearn.utils.validation import check_is_fitted
import numpy as np
import yaml
from typing import Any, TypeAlias
from itertools import combinations

__all__ = ['to_neonsvm', 'SklearnSVMModel']

SklearnSVMModel: TypeAlias = SVC | NuSVC | LinearSVC | SVR | NuSVR | LinearSVR | OneClassSVM

def kernel_object(model: SklearnSVMModel) -> dict[str, Any]:
    if isinstance(model, (LinearSVC, LinearSVR)) or model.kernel == 'linear':
        return {
            'type': 'linear'
        }

    gamma = model._gamma.item() if isinstance(model._gamma, (np.number, np.ndarray)) else model._gamma

    match model.kernel:
        case 'poly':
            return {
                'type': 'polynomial',
                'bias': model.coef0,
                'degree': model.degree,
                'gamma': gamma
            }
        case 'rbf':
            return {
                'type': 'rbf',
                'gamma': gamma
            }
        case 'sigmoid':
            return {
                'type': 'sigmoid',
                'bias': model.coef0,
                'gamma': gamma
            }
 
    raise ValueError(f'Kernel type "{model.kernel}" is not supported. Supported ones: "linear", "poly", "rbf", "sigmoid"') 

def optimize_support_vectors(support_vectors: np.ndarray, dual_coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique_vectors, inverse_indexes = np.unique(support_vectors, axis=0, return_inverse=True)
    compressed_coefficients = np.zeros(unique_vectors.shape[0], dtype=dual_coefficients.dtype)
    np.add.at(compressed_coefficients, inverse_indexes, dual_coefficients)

    meaningful_coefficients = compressed_coefficients != 0
    return unique_vectors[meaningful_coefficients], compressed_coefficients[meaningful_coefficients]

def support_vectors_object(support_vectors: np.ndarray, dual_coefficients: np.ndarray) -> list[dict[str, Any]]:
    support_vectors, dual_coefficients = optimize_support_vectors(support_vectors, dual_coefficients)

    return [
        {
            'coefficient': coefficient.item(),
            'vector': support_vector.tolist()
        } if coefficient != 1 else {
            'vector': support_vector.tolist()
        }
        for support_vector, coefficient in zip(support_vectors, dual_coefficients)
    ]

def sanity_check_features(n_features: int) -> np.ndarray:
    features = np.eye(n_features, dtype=np.float64)
    random_features = np.random.random((1, n_features))
    return np.concat((features, random_features))

def classification_sanity_check_object(model: SklearnSVMModel, feature: np.ndarray) -> dict[str, Any]:
    check_object = {
        'features': feature.tolist(),
        'label': model.predict(feature.reshape((1, -1))).item()
    }

    if hasattr(model, 'probability') and model.probability:
        check_object['probabilities'] = model.predict_proba(feature.reshape((1, -1)))[0].tolist()
    
    return check_object

def regression_sanity_check_object(model: SklearnSVMModel, feature: np.ndarray) -> dict[str, Any]:
    return {
        'features': feature.tolist(),
        'value': model.predict(feature.reshape((1, -1))).item()
    }

def to_neonsvm(model: SklearnSVMModel, *, include_checks=False, **yaml_kwargs: dict[str, Any]) -> str:
    if not isinstance(model, (SVC, NuSVC, LinearSVC, SVR, NuSVR, LinearSVR, OneClassSVM)):
        raise ValueError(f'Unsupported model of type {type(model).__name__}. Supported ones: SVC, NuSVC, LinearSVC, SVR, NuSVR, LinearSVR, OneClassSVM')

    check_is_fitted(model, msg='Model is not fitted')

    model_object = {
        'version': '1.0'
    }

    if isinstance(model, (SVC, NuSVC)):
        if model.break_ties:
            raise ValueError(f'{type(model).__name__} models with parameter break_ties={model.break_ties} are not supported')

        labels = model.classes_.tolist()

        model_object['svc'] = {
            'labels': labels,
            'multiclass-strategy': 'one-vs-one',
            'kernel': kernel_object(model)
        }
            
        # binary classifiers
        model_object['svc']['binary-classifiers'] = []

        j_coeff = 0
        k_coeff = 1
        support_vectors_start_index = np.cumsum(np.concat(([0], model.n_support_)))[:-1]
        for i, ((j, false_label), (k, true_label)) in enumerate(combinations(enumerate(labels), 2)):
            # "hard to grasp" dual coefficients layout traversal
            if j_coeff >= len(labels) - 1 or k_coeff >= len(labels):
                j_coeff = j
                k_coeff = j_coeff + 1

            start_index = support_vectors_start_index[j]
            false_label_support_vectors = model.support_vectors_[start_index:start_index + model.n_support_[j]]
            false_label_coefficients = model.dual_coef_[j_coeff, start_index:start_index + model.n_support_[j]]

            start_index = support_vectors_start_index[k]
            true_label_support_vectors = model.support_vectors_[start_index:start_index + model.n_support_[k]]
            start_index = support_vectors_start_index[k_coeff]
            true_label_coefficients = model.dual_coef_[j, start_index:start_index + model.n_support_[k_coeff]]

            j_coeff += 1
            k_coeff += 1

            classifier_object = {
                'false-label': false_label,
                'true-label': true_label,
                'bias': model.intercept_[i].item(),
                'support-vectors': support_vectors_object(np.concat((false_label_support_vectors, true_label_support_vectors)), np.concat((false_label_coefficients, true_label_coefficients))) 
            }

            if model.probability:
                classifier_object['platt-probability'] = {
                    'a': model.probA_[i].item(),
                    'b': model.probB_[i].item()
                }
            
            model_object['svc']['binary-classifiers'].append(classifier_object)

        # sanity checks (will be removed in future)
        if include_checks:
            n_features = model.support_vectors_.shape[1]
            model_object['svc']['sanity-checks'] = [
                classification_sanity_check_object(model, feature) for feature in  sanity_check_features(n_features)
            ]
    
    elif isinstance(model, LinearSVC):
        if model.multi_class != 'ovr':
            raise ValueError(f'{type(model).__name__} models with parameter multi_class="{model.multi_class}" are not supported')

        labels = model.classes_.tolist()

        model_object['svc'] = {
            'labels': labels,
            'multiclass-strategy': 'one-vs-rest' if len(labels) > 2 else 'one-vs-one',
            'kernel': kernel_object(model)
        }

        # binary classifiers
        model_object['svc']['binary-classifiers'] = []
        if len(labels) == 2:
            model_object['svc']['binary-classifiers'].append({
                'false-label': labels[0],
                'true-label': labels[1],
                'bias': model.intercept_.item(),
                'support-vectors': support_vectors_object(model.coef_[0], np.array([1.0]))
            })
        else:
            for i, true_label in enumerate(labels):
                model_object['svc'] ['binary-classifiers'].append({
                    'true-label': true_label,
                    'bias': model.intercept_[i].item(),
                    'support-vectors': support_vectors_object(model.coef_[i].reshape((1, -1)), np.array([1.0]))
                })

        # sanity checks (will be removed in future)
        if include_checks:
            n_features = model.coef_.shape[1]
            model_object['svc']['sanity-checks'] = [
                classification_sanity_check_object(model, feature) for feature in sanity_check_features(n_features)
            ]
    
    elif isinstance(model, (SVR, NuSVR, LinearSVR)):
        model_object['svr'] = {
            'kernel': kernel_object(model),
            'bias': model.intercept_.item(),
            'support-vectors': support_vectors_object(model.support_vectors_, model.dual_coef_[0])
        }

        # sanity checks (will be removed in future)
        if include_checks:
            n_features = model.support_vectors_.shape[1]
            model_object['svr']['sanity-checks'] = [
                regression_sanity_check_object(model, feature) for feature in sanity_check_features(n_features)
            ]
    
    elif isinstance(model, OneClassSVM):
        model_object['svc'] = {
            'labels': [-1, 1],
            'multiclass-strategy': 'one-vs-one',
            'kernel': kernel_object(model),
            'binary-classifiers': [
                {
                    'false-label': -1,
                    'true-label': 1,
                    'bias': model.intercept_.item(),
                    'support-vectors': support_vectors_object(model.support_vectors_, model.dual_coef_[0])
                }
            ]
        }

        # sanity checks (will be removed in future)
        if include_checks:
            n_features = model.support_vectors_.shape[1]
            model_object['svc']['sanity-checks'] = [
                classification_sanity_check_object(model, feature) for feature in sanity_check_features(n_features)
            ]
    
    yaml_kwargs = {
        'default_flow_style': None,
        'sort_keys': False,
        'width': float('inf'),
        **yaml_kwargs
    }
    return yaml.dump(model_object, None, **yaml_kwargs)
