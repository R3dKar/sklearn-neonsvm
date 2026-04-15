from sklearn.svm import SVC, NuSVC, LinearSVC, SVR, NuSVR, LinearSVR
import numpy as np
import yaml
from typing import Any
from itertools import combinations

__all__ = ['to_neonsvm']

def get_classification_sanity_check_object(model: Any, features: np.ndarray) -> dict[str, Any]:
    check_object = {
        'features': features.tolist(),
        'label': model.predict(features.reshape((1, -1))).item()
    }

    if hasattr(model, 'probability') and model.probability:
        check_object['probabilities'] = model.predict_proba(features.reshape((1, -1)))[0].tolist()
    
    return check_object

def get_regression_sanity_check_object(model: Any, features: np.ndarray) -> dict[str, Any]:
    return {
        'features': features.tolist(),
        'value': model.predict(features.reshape((1, -1))).item()
    }

def get_kernel_object(model: Any) -> dict[str, Any]:
    if isinstance(model, (LinearSVC, LinearSVR)) or model.kernel == 'linear':
        return {
            'type': 'linear'
        }

    match model.kernel:
        case 'poly':
            return {
                'type': 'polynomial',
                'degree': model.degree,
                'bias': model.coef0,
                'gamma': model._gamma.item()
            }
        case 'rbf':
            return {
                'type': 'rbf',
                'gamma': model._gamma.item()
            }
        case 'sigmoid':
            return {
                'type': 'sigmoid',
                'bias': model.coef0,
                'gamma': model._gamma.item()
            }
 
    raise ValueError(f'Kernel type "{model.kernel}" is not supported. Supported ones: "linear", "poly", "rbf", "sigmoid"') 

def optimize_support_vectors(support_vectors: np.ndarray, dual_coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique_vectors, inverse_indexes = np.unique(support_vectors, axis=0, return_inverse=True)
    compressed_coefficients = np.zeros(unique_vectors.shape[0], dtype=dual_coefficients.dtype)
    np.add.at(compressed_coefficients, inverse_indexes, dual_coefficients)

    meaningful_coefficients = compressed_coefficients != 0
    return unique_vectors[meaningful_coefficients], compressed_coefficients[meaningful_coefficients]

def to_neonsvm(model: Any, **yaml_kwargs: dict[str, Any]) -> str:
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
            'kernel': get_kernel_object(model)
        }
            
        # binary classifiers
        model_object['svc']['binary-classifiers'] = []

        j_coeff = 0
        k_coeff = 1
        support_vectors_start_index = np.cumsum(np.concatenate(([0], model.n_support_)))[:-1]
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

            support_vectors, dual_coefficients = optimize_support_vectors(np.concat((false_label_support_vectors, true_label_support_vectors)), np.concat((false_label_coefficients, true_label_coefficients)))

            j_coeff += 1
            k_coeff += 1

            classifier_object = {
                'false-label': false_label,
                'true-label': true_label,
                'bias': model.intercept_[i].item(),
                'support-vectors': [
                    { 
                        'coefficient': coefficient.item(),
                        'vector': support_vector.tolist() 
                    } 
                    for support_vector, coefficient in zip(support_vectors, dual_coefficients) 
                ] 
            }

            if model.probability:
                classifier_object['platt-probability'] = {
                    'a': model.probA_[i].item(),
                    'b': model.probB_[i].item()
                }
            
            model_object['svc']['binary-classifiers'].append(classifier_object)

        # sanity checks (will be removed in future)
        n_features = model.support_vectors_.shape[1]
        model_object['svc']['sanity-checks'] = []
        for i in range(n_features):
            features = np.zeros((n_features, ))
            features[i] = 1

            model_object['svc']['sanity-checks'].append(get_classification_sanity_check_object(model, features))
        
        random_features = np.random.random((n_features,))
        model_object['svc']['sanity-checks'].append(get_classification_sanity_check_object(model, random_features))
    
    elif isinstance(model, LinearSVC):
        if model.multi_class != 'ovr':
            raise ValueError(f'{type(model).__name__} models with parameter multi_class="{model.multi_class}" are not supported')

        labels = model.classes_.tolist()

        model_object['svc'] = {
            'labels': labels,
            'multiclass-strategy': 'one-vs-rest' if len(labels) > 2 else 'one-vs-one',
            'kernel': get_kernel_object(model)
        }

        # binary classifiers
        model_object['svc']['binary-classifiers'] = []
        if len(labels) == 2:
            model_object['svc']['binary-classifiers'].append({
                'false-label': labels[0],
                'true-label': labels[1],
                'bias': model.intercept_.item(),
                'support-vectors': [
                    {
                        'coefficient': 1.0,
                        'vector': model.coef_[0].tolist()
                    }
                ]
            })
        else:
            for i, true_label in enumerate(labels):
                model_object['svc'] ['binary-classifiers'].append({
                    'true-label': true_label,
                    'bias': model.intercept_[i].item(),
                    'support-vectors': [
                        {
                            'coefficient': 1.0,
                            'vector': model.coef_[i].tolist()
                        }
                    ]
                })

        # sanity checks (will be removed in future)
        n_features = model.coef_.shape[1]
        model_object['svc']['sanity-checks'] = []
        for i in range(n_features):
            features = np.zeros((n_features,))
            features[i] = 1

            model_object['svc']['sanity-checks'].append(get_classification_sanity_check_object(model, features))
        
        random_features = np.random.random((n_features,))
        model_object['svc']['sanity-checks'].append(get_classification_sanity_check_object(model, random_features))
    
    elif isinstance(model, (SVR, NuSVR, LinearSVR)):
        support_vectors, dual_coefficients = optimize_support_vectors(model.support_vectors_, model.dual_coef_[0])

        model_object['svr'] = {
            'kernel': get_kernel_object(model),
            'bias': model.intercept_.item(),
            'support-vectors': [
                {
                    'coefficient': coefficient.item(),
                    'vector': support_vector.tolist()
                }
                for support_vector, coefficient in zip(support_vectors, dual_coefficients)
            ]
        }

        # sanity checks (will be removed in future)
        n_features = model.support_vectors_.shape[1]
        model_object['svr']['sanity-checks'] = []
        for i in range(n_features):
            features = np.zeros((n_features,))
            features[i] = 1

            model_object['svr']['sanity-checks'].append(get_regression_sanity_check_object(model, features))
        
        random_features = np.random.random((n_features,))
        model_object['svr']['sanity-checks'].append(get_regression_sanity_check_object(model, random_features))
    
    else:
        raise ValueError(f'Unsupported model of type {type(model).__name__}. Supported ones: SVC, NuSVC, LinearSVC, SVR, NuSVR, LinearSVR')
    
    yaml_kwargs = {
        'default_flow_style': None,
        'sort_keys': False,
        'width': float('inf'),
        **yaml_kwargs
    }
    return yaml.dump(model_object, None, **yaml_kwargs)
