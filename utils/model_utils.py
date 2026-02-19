import json
import joblib
import os
import pandas as pd
import xgboost as xgb
import numpy as np
import torch
import time
import traceback
import difflib
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GridSearchCV,ParameterGrid
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score,precision_score, recall_score, f1_score, roc_auc_score, make_scorer
from .data_utils import create_category_mapping
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import cross_val_score, cross_validate, StratifiedKFold, LeaveOneOut
from sklearn.utils import shuffle
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.utils import estimator_html_repr
from typing import List

from sentence_transformers import SentenceTransformer


class SafeTfidfVectorizer(TfidfVectorizer):
    def fit(self, raw_documents, y=None):
        try:
            return super().fit(raw_documents, y)
        except ValueError as e:
            if "After pruning, no terms remain" in str(e):
                # print("Warning: No terms remain after pruning. Retrying with min_df=1, max_df=1.0")
                self.set_params(min_df=1, max_df=1.0)
                return super().fit(raw_documents, y)
            else:
                raise

    def fit_transform(self, raw_documents, y=None):
        try:
            return super().fit_transform(raw_documents, y)
        except ValueError as e:
            if "After pruning, no terms remain" in str(e):
                # print("Warning: No terms remain after pruning. Retrying with min_df=1, max_df=1.0")
                self.set_params(min_df=1, max_df=1.0)
                return super().fit_transform(raw_documents, y)
            else:
                raise

class CategorySelector(BaseEstimator, TransformerMixin):
    """Selects specified categorical columns from a DataFrame."""
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[self.columns]

# Add this class to select numeric columns
class NumericSelector(BaseEstimator, TransformerMixin):
    """Selects all numeric columns from a DataFrame."""
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[self.columns]
    
class TextSelector(BaseEstimator, TransformerMixin):
    """Selects a specified column from a DataFrame."""
    def __init__(self, column_name):
        self.column_name = column_name

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        # print('----------------------------')
        # print(X, len(X))
        # print('----------------------------')

        return X[self.column_name]

class DebugTransformer(TransformerMixin):
    def __init__(self, stage_name=""):
        self.stage_name = stage_name

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # print(X)
        # print(f"Data shape at {self.stage_name} stage:", X.shape) # Uncomment this print data shapes
        return X


class PrecomputedEmbeddingTransformer(BaseEstimator, TransformerMixin):
    """Handles pre-computed embeddings"""
    def __init__(self, embeddings):
        self.embeddings = embeddings
        if not isinstance(embeddings, np.ndarray):
            self.embeddings = np.array(embeddings)
        self.indices = None

    def fit(self, X, y=None):
        # Store the indices of the current fold
        if hasattr(X, 'index'):
            self.indices = X.index
            # print(self.indices)
        else:
            self.indices = np.arange(len(X))
        return self

    def transform(self, X):
        # Get current indices
        if hasattr(X, 'index'):
            current_indices = X.index
        else:
            current_indices = np.arange(len(X))

        # Select only the embeddings for the current samples
        # print('CUR_EMBEDDINGS_LEN',len(self.embeddings))
        # print('CUR_INDICES_LEN',len(current_indices))
        selected_embeddings = self.embeddings[current_indices]
        
        if len(selected_embeddings) != len(X):
            raise ValueError(f"Number of samples in X ({len(X)}) does not match "
                           f"number of selected embeddings ({len(selected_embeddings)})")
        
        return selected_embeddings
        
    def get_feature_names_out(self, input_features=None):
        """Return feature names for output features."""
        n_dimensions = self.embeddings.shape[1]
        return [f'dim_{i}' for i in range(n_dimensions)]

# class VerboseGridSearchCV(GridSearchCV):
#     def fit(self, X, y=None, **fit_params):
#         n_candidates = len(list(ParameterGrid(self.param_grid)))
#         print('__________________________________________________________')
#         print(f"\nTotal iterations: {n_candidates}\n")
#         print('__________________________________________________________')
        
#         results = super().fit(X, y, **fit_params)
        
#         for i, (params, mean_score, scores) in enumerate(zip(results.cv_results_['params'], 
#                                                              results.cv_results_['mean_test_score'], 
#                                                              results.cv_results_['std_test_score'])):
#             if (i+1) % 1000 == 0:
#                 print(f"[Iteration {i+1}/{n_candidates}] Parameters: {params}",  flush=True)
#             # print(f"Parameters: {params}")
        
#         return results
    
# from sklearn.model_selection import GridSearchCV, ParameterGrid
# import numpy as np

# class VerboseGridSearchCV(GridSearchCV):
#     def __init__(self, estimator, param_grid, scoring=None, n_jobs=None,
#                  refit=True, cv=None, verbose=0, pre_dispatch='2*n_jobs',
#                  error_score=np.nan, return_train_score=False):
#         super().__init__(
#             estimator=estimator,
#             param_grid=param_grid,
#             scoring=scoring,
#             n_jobs=n_jobs,
#             refit=refit,
#             cv=cv,
#             verbose=verbose,
#             pre_dispatch=pre_dispatch,
#             error_score=error_score,
#             return_train_score=return_train_score
#         )
#         self.completed_iterations = 0
#         self.n_candidates = 0

#     def fit(self, X, y=None, **fit_params):
#         self.n_candidates = len(list(ParameterGrid(self.param_grid)))
#         print('__________________________________________________________')
#         print(f"\nTotal iterations: {self.n_candidates}\n")
#         print('__________________________________________________________')
#         self.completed_iterations = 0
#         return super().fit(X, y, **fit_params)

#     def _run_search(self, evaluate_candidates):
#         """Run search with progress tracking"""
#         all_candidates = list(ParameterGrid(self.param_grid))
#         batch_size = 500  # Adjust this based on your needs
        
#         for i in range(0, len(all_candidates), batch_size):
#             batch = all_candidates[i:i + batch_size]
            
#             # Evaluate this batch
#             evaluate_candidates(batch)
            
#             # Update progress
#             self.completed_iterations += len(batch)
#             print(f"Progress: {self.completed_iterations}/{self.n_candidates} iterations completed")
#             print(f"Remaining: {self.n_candidates - self.completed_iterations} iterations")
#             print('__________________________________________________________')
# class VerboseGridSearchCV(GridSearchCV):
#     def __init__(self, estimator, param_grid, scoring=None, n_jobs=None,
#                  refit=True, cv=None, verbose=0, pre_dispatch='2*n_jobs',
#                  error_score=np.nan, return_train_score=False):
#         super().__init__(
#             estimator=estimator,
#             param_grid=param_grid,
#             scoring=scoring,
#             n_jobs=n_jobs,
#             refit=refit,
#             cv=cv,
#             verbose=verbose,
#             pre_dispatch=pre_dispatch,
#             error_score=error_score,
#             return_train_score=return_train_score
#         )
#         self.completed_iterations = 0
#         self.n_candidates = 0

#     def fit(self, X, y=None, **fit_params):
#         self.n_candidates = len(list(ParameterGrid(self.param_grid)))
#         print('__________________________________________________________')
#         print(f"\nTotal iterations: {self.n_candidates}\n")
#         print('__________________________________________________________')
#         self.completed_iterations = 0
#         return super().fit(X, y, **fit_params)

    # def _run_search(self, evaluate_candidates):
    #     """Run search with progress tracking"""
    #     all_candidates = list(ParameterGrid(self.param_grid))
    #     batch_size = 500  # Adjust this based on your needs
        
    #     for i in range(0, len(all_candidates), batch_size):
    #         batch = all_candidates[i:i + batch_size]
            
    #         # Evaluate this batch
    #         evaluate_candidates(batch)
            
    #         # Update progress
    #         self.completed_iterations += len(batch)
    #         print(f"Progress: {self.completed_iterations}/{self.n_candidates} iterations completed")
    #         print(f"Remaining: {self.n_candidates - self.completed_iterations} iterations")
    #         print('__________________________________________________________')

class VerboseGridSearchCV(GridSearchCV):
    def fit(self, X, y=None, **fit_params):
        n_candidates = len(list(ParameterGrid(self.param_grid)))
        print(f"\nTotal iterations: {n_candidates}\n")
        
        results = super().fit(X, y, **fit_params)
        
        for i, (params, mean_score, scores) in enumerate(zip(results.cv_results_['params'], 
                                                             results.cv_results_['mean_test_score'], 
                                                             results.cv_results_['std_test_score'])):
            print(f"[Iteration {i+1}/{n_candidates}] Parameters: {params}",  flush=True)
            # print(f"Parameters: {params}")
            print(f"Mean CV Score: {mean_score:.4f} (±{scores:.4f})\n",  flush=True)
        
        return results
def text_cols_with_char_lengths(X_train, text_columns, numberOfDimensions):
    # Calculate average char count for each column
    average_char_counts = []

    total_length = 0
    for col in text_columns:
        avg_length = X_train[col].apply(len).mean()  # Calculate average length
        total_length += avg_length
        average_char_counts.append((col, avg_length))  # Append as tuple

    text_and_k = [(col, max(20, int( (cnt/ total_length)*2*numberOfDimensions ))) for col,cnt in average_char_counts] 

    # Output result
    # print(average_char_counts)
    return average_char_counts, text_and_k


def construct_param_grid(params,text_columns, numberOfDimensions, classifier):
    param_grid = {}
    vectorizer_params = {'word_vectorizer': {}, 'char_vectorizer': {}, 'char_wb_vectorizer': {}}
    classifier_params = {}
    reducer_params = {}
    select_k_params = {}
    # Process vectorizer parameters
    total_len = 0
    for _,avg_len in text_columns:
        total_len += avg_len

    for col,char_length in text_columns:
        for vectorizer_name, vectorizer_params_dict in params['tfidf'].items():
            for param_name, param_value in vectorizer_params_dict.items():

                # check if param_name contains name, if it does then 
                if "range" in param_name:
                    ## check if it is multi dimensional, if it is then, consider it for gridsearch
                    if all(isinstance(i, list) for i in param_value):
                        param_grid[
                           f'features__text_and_embedding__union__text_feature_union__text_features_{col}__vectorizers__{vectorizer_name}__{param_name}' 
                        ] = [tuple(i) for i in param_value]
                    else:
                        # If it isn't multi dimensional only use it for building pipeline, not the gridsearch
                        vectorizer_params[vectorizer_name][param_name] = tuple(param_value)
                else:
                    # for those that don't contain 'range' in their name, but are list
                    if isinstance(param_value, list):
                        # If if is list then, consider it for gridsearch 
                        param_grid[
                            f'features__text_and_embedding__union__text_feature_union__text_features_{col}__vectorizers__{vectorizer_name}__{param_name}'
                        ] = param_value
                    else:
                        # Else only use it for building pipeline, not the gridsearch
                        vectorizer_params[vectorizer_name][param_name] = param_value

        # print(params)
        if isinstance(params['feature_selection']['truncated_svd']['n_components'], list):
            param_grid[
                f'features__text_and_embedding__union__text_feature_union__text_features_{col}__select_k_best__k'
            ] = [max(20, int((char_length / total_len) * 2 * dim)) for dim in params['feature_selection']['truncated_svd']['n_components']]
        else:
            dim = params['feature_selection']['truncated_svd']['n_components']
            # print('DIMM', dim)
            select_k_params[f'{col}_k'] = max(20, int((char_length / total_len) * 2 * dim))

    # Process reducer i.e truncatedSVD parameters, if  numberOfDimensions isnot 0 then only add the feature selection method
    if numberOfDimensions != 0:
        for param_name, param_value in params['feature_selection']['truncated_svd'].items():
            if isinstance(param_value, list):
                param_grid[f'features__text_and_embedding__reducer__{param_name}'] = param_value
            else:
                reducer_params[param_name] = param_value

    # Process classifier parameters

    for param_name, param_value in params['classifier'][classifier].items():
        
        # Check if classifier parameters are list, if it is then consider it for gridsearch, else don't
        if isinstance(param_value, list):
            param_grid[f'classifier__{param_name}'] = param_value
        else:
            classifier_params[param_name] = param_value
            
    return param_grid, vectorizer_params, classifier_params, reducer_params, select_k_params



def output_feature_selection_details(best_pipeline, output_path, numberOfDimensions):
    """
    Output details about selected features across all text columns
    """

    # Access the FeatureUnion
    feature_union = best_pipeline.named_steps['features']

    for name, transformer in feature_union.transformer_list:
        # Check if this is a text features transformer
        if name.startswith('text_features'):
            for sname,stransformer in transformer.named_steps['text_feature_union'].transformer_list:
                # print(sname)
                # for vname, vtransformer in stransformer.named_steps['vectorizers'].transformer_list:
                #     print(vname)
            # Access the SelectKBest transformer 
                select_k_best = stransformer.named_steps['select_k_best']
                selected_indices = select_k_best.get_support(indices=True) 

                vectorizers = stransformer.named_steps['vectorizers']
                
                # Collect feature names from all vectorizers for this column
                column_feature_names = []
                for vect_name, vectorizer in vectorizers.transformer_list:
                    column_feature_names.extend([f"{feature}" for feature in vectorizer.get_feature_names_out()])
                
                selected_features = [column_feature_names[i] for i in selected_indices]
                scores = select_k_best.scores_[selected_indices]

                # Create a temporary DataFrame for this column's features
                column_df = pd.DataFrame({
                    'feature': selected_features,
                    'score': scores,
                }).sort_values(by='score', ascending=False, ignore_index=True)

                output_file = os.path.join(output_path,f'{sname}.csv')
                column_df.to_csv(output_file, index=False)
                # print(f'{name}\n')
                # print(column_df.head(200))

    print(f"\n** Full feature selection details saved to path {output_path} **")

def construct_param_grid_and_pipeline(params, numberOfDimensions, csv_columns, plugin_parameters, text_cols_with_avg_lengths, all_columns, embeddings):
    """Construct a parameter grid for GridSearchCV and a pipeline from JSON parameters."""

    params_fields = plugin_parameters['fields']
    classifier = plugin_parameters['classifier']
    
    category_columns = all_columns['categorical']
    # category_columns.remove('category')

    numeric_features = all_columns['numeric'] + csv_columns
    numeric_features.remove('ED_ENC_NUM') 
    numeric_features.remove('_target_') 
    # numeric_features =  ['NChars', 'NWords'] 
    
    print('\n*** FEATURES ***\n')
    print('TEXT FEATURES with average character lengths : ', text_cols_with_avg_lengths)
    print('CATEGORICAL FEATURES: ', category_columns)
    print(f'NUMERIC FEATURES: ', numeric_features)
    
    param_grid, vectorizer_params, classifier_params, reducer_params,select_k_params = construct_param_grid(params,text_cols_with_avg_lengths, numberOfDimensions, classifier) 

    if numberOfDimensions:
        print('SelectKBest parameters: ', select_k_params)
    # Add a pipeline for numeric features if numeric_features is not empty
    if numeric_features:
        numeric_transformer = Pipeline(steps=[
            ('selector', NumericSelector(columns=numeric_features)),
            ('scaler', StandardScaler())  # Scale the numeric features
        ])

    # Add a pipeline for categorical features if category_columns is not empty
    if category_columns:
        categorical_transformer = Pipeline(steps=[
            ('selector', CategorySelector(columns=category_columns)),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))  # One-hot encode the categorical features
        ])

    grid_search = True if isinstance(params['feature_selection']['truncated_svd']['n_components'], list) else False

    # --- Build the text+embedding branch ---
    text_and_embedding_union = []
    if len(text_cols_with_avg_lengths) > 0:
        text_and_embedding_union.append(
            ('text_feature_union', FeatureUnion([
                (f'text_features_{col}', Pipeline([
                    ('text_selector', TextSelector(column_name=col)),
                    ('vectorizers', FeatureUnion([
                        ('word_vectorizer', SafeTfidfVectorizer(**vectorizer_params['word_vectorizer'])),
                        ('char_vectorizer', SafeTfidfVectorizer(**vectorizer_params['char_vectorizer'])),
                        ('char_wb_vectorizer', SafeTfidfVectorizer(**vectorizer_params['char_wb_vectorizer']))
                    ])),
                    *([('select_k_best', SelectKBest(chi2) if grid_search else SelectKBest(chi2, k=select_k_params[f'{col}_k']))]
                      if numberOfDimensions != 0 else [])
                ])) for col, _ in text_cols_with_avg_lengths
            ]))
        )
    if len(embeddings) > 0:
        # print('yoo embeddings len,', len(embeddings))
        text_and_embedding_union.append(('embeddings_features', PrecomputedEmbeddingTransformer(embeddings)))

    text_and_embedding_pipeline = []
    if text_and_embedding_union:
        text_and_embedding_pipeline.append(
            ('text_and_embedding', Pipeline([
                ('union', FeatureUnion(text_and_embedding_union)),
                *([('reducer', TruncatedSVD(**reducer_params))]
                  if numberOfDimensions != 0 else [])
            ]))
        )

    # --- Build the top-level pipeline list ---
    pipeline_list = [
        ('features', FeatureUnion([
            # Text+embedding branch (with SVD if enabled)
            *text_and_embedding_pipeline,
            # Numeric features (no SVD)
            *([('numeric_features', numeric_transformer)] if numeric_features else []),
            # Categorical features (no SVD)
            *([('categorical_features', categorical_transformer)] if category_columns else []),
        ])),
        ('debug', DebugTransformer(stage_name="after combining categorical and numeric columns with TF-IDF"))
    ]

    # Add classifier
    if classifier == 'SGDClassifier':
        pipeline_list.append(('classifier', OneVsRestClassifier(SGDClassifier(**classifier_params))))
    elif classifier == 'XGBoost':
        # print('using XGBOOST')
        pipeline_list.append(('classifier', xgb.XGBClassifier(**classifier_params)))
    elif classifier == 'RandomForestClassifier':
        pipeline_list.append(('classifier', RandomForestClassifier(**classifier_params)))

    pipeline = Pipeline(pipeline_list)
    return pipeline, param_grid, text_cols_with_avg_lengths, numeric_features, category_columns
 

def train_with_grid_search(X_train, y_train, params,numberOfDimensions, output_path, default_params_path,plugin_parameters,categories,all_columns, use_grid_search):
    """Train a pipleine using gridsearch""" 

    # print(params)
    # Encode string labels to numeric for compatibility
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train)

    # Save the LabelEncoder, will be used in labeling testing data
    joblib.dump(label_encoder, os.path.join(output_path, f"label_encoder.pkl"))

    # list for all the columns from csv file
    csv_columns = [columns for columns in X_train.columns if columns.startswith('regex')] 
    text_cols_with_avg_lengths, text_colos_with_k_sizes =  text_cols_with_char_lengths(X_train, all_columns['text'],numberOfDimensions)
     
    if plugin_parameters.get('sentencesDatabasePath',''):
        embeddings, mean_dim, max_dim = get_pooled_embeddings(target_df=X_train, output_path=output_path, params=plugin_parameters, train_or_test='train')
    else:
        embeddings, mean_dim, max_dim = [], 0, 0  
    # Construct pipeline. i.e use TF-IDF vectorizers for text and scale the numeric data and then combine all the features along the feature axis
    pipeline, param_grid,text_columns, numeric_columns, category_columns =  construct_param_grid_and_pipeline(params, numberOfDimensions, csv_columns, plugin_parameters, text_cols_with_avg_lengths,all_columns, embeddings)


    for item in category_columns:
        print(f'\nUnique Categorical values for column {item}: \n {X_train[item].unique()} \n')
        

    best_params_path = os.path.join(output_path, 'best_parameters.json')
    if use_grid_search:
        print('\n*** Parameters that will be used in gridsearch ***\n\n', pd.DataFrame(param_grid.items(), columns=['feature_name', 'values'] ))
        # grid_search = GridSearchCV(pipeline, param_grid, cv=5, n_jobs=-1, verbose=0) 
        
        # grid_search = GridSearchCV(pipeline, param_grid, cv=5, n_jobs=-1, verbose=1) 
        grid_search = GridSearchCV(pipeline, param_grid, cv=5, n_jobs=-1, verbose=100)
        #  grid_search = GridSearchCV(pipeline, param_grid, cv=5, n_jobs=-1, verbose=0)
        grid_search.fit(X_train, y_train)
        best_pipeline = grid_search.best_estimator_
        best_params = grid_search.best_params_ # Extract and save the best hyperparameters
        # best_params_path = os.path.join(output_path, 'best_parameters.json') # Save best parameters as a JSON file
        with open(best_params_path, 'w') as json_file:
            json.dump(best_params, json_file, indent=4)
        try:
            update_parameters(default_params_path, best_params_path, output_path, plugin_parameters['classifier'])
        except Exception as e:
            print(f'Error while updating the new plugin parameters file: More info:\n {e}')
        
    else:
        # This case handles when we don't want to use gridsearch instead, we only use our DefaultPluginParameters.json 
        pipeline.fit(X_train, y_train)
        best_pipeline = pipeline

    # output features using select_k_best
    if numberOfDimensions:
        output_feature_selection_details(best_pipeline, output_path, numberOfDimensions)

    include_reducer = True if numberOfDimensions !=0 else False
    feature_name_list = get_feature_names(best_pipeline,include_reducer) # Get all the feature name lists from pipeline

    # print('FEATURE NAMEs', len(feature_name_list))
    # print(feature_name_list) 
    # Perform cross-validation using the new function
    print(perform_cross_validation(best_pipeline, X_train, y_train, categories))

    # Get the feature importance scores for 'RandomForestClassifier and 'XGBoost'
    if plugin_parameters['classifier'] == 'RandomForestClassifier' or plugin_parameters['classifier'] == 'XGBoost':
        # Output feature importances
        feature_importances = list(best_pipeline.named_steps['classifier'].feature_importances_)

    # Get feature importance scores for linear model i.e SGDClassifier
    # Get feature importance scores for linear model i.e SGDClassifier
    elif plugin_parameters['classifier'] == 'SGDClassifier':
        try:
            # Initialize feature importances array with the correct size
            n_features = len(feature_name_list)
            feature_importances = np.zeros(n_features)
            
            # Access the underlying estimators in OneVsRestClassifier
            if hasattr(best_pipeline.named_steps['classifier'], 'estimators_'):
                for estimator in best_pipeline.named_steps['classifier'].estimators_:
                    if hasattr(estimator, 'coef_'):
                        # Make sure we're using the right shape
                        coef = estimator.coef_
                        if coef.ndim > 1:
                            coef = coef[0]  # Take first row if 2D
                        if len(coef) != n_features:
                            print(f"Warning: Coefficient dimension ({len(coef)}) doesn't match feature dimension ({n_features})")
                            continue
                        feature_importances += np.abs(coef)
                
                # Normalize if we have non-zero importances
                if np.sum(feature_importances) > 0:
                    feature_importances = feature_importances / np.sum(feature_importances)
            else:
                print("Warning: Classifier doesn't have estimators_")
                feature_importances = np.ones(n_features) / n_features
                
        except Exception as e:
            print(f"Warning: Could not calculate feature importances: {str(e)}")
            feature_importances = np.ones(n_features) / n_features
    feature_importance_dict = dict(zip(feature_name_list, feature_importances))
    # print(feature_importance_dict)


    # print('IMP', feature_importance_dict)
    # Print feature importances 
    combine_feature_importance(feature_importance_dict)

    # feature_list = get_feature_names_from_pipeline(pipeline, text_columns, numeric_columns, category_columns)

    # print(feature_list) 
    # Save the pipeline
    joblib.dump(best_pipeline, os.path.join(output_path, f"pipeline.pkl"))
    print('*** Pipeline saved as [ pipeline.pkl ] at folder [', output_path, ']')

    # print_truncated_feature_names(pipeline=pipeline)
    # output_pipeline_html(best_pipeline, output_path)
    output_svd_dimension_report(best_pipeline, output_path, mean_dim, max_dim)
    # output_selectkbest_features(best_pipeline, output_path) 
    
    return best_pipeline



def perform_cross_validation(pipeline, X_train, y_train, categories):
    """Perform cross-validation and return the results."""
    
    scoring_metrics = ['roc_auc', 'precision', 'recall', 'accuracy', 'f1']
    # Check the minimum number of samples in any class
    min_class_size = np.min(np.bincount(y_train))
    
    # Define cross-validation strategy
    if min_class_size > 1:
        n_splits = min(5, min_class_size)  # Use at most 5 splits or the size of the smallest class
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    else:
        print("Warning: Smallest class has only 1 sample. Using LeaveOneOut cross-validation.")
        cv = LeaveOneOut()

    # Cross-validation
    print("Performing cross-validation...")

    # Custom scorer for precision with zero_division parameter
    precision_scorer = make_scorer(precision_score, average='macro', zero_division=1)

    cross_val_scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        scoring={
            'roc_auc': 'roc_auc_ovr',
            'precision': precision_scorer,
            'recall': 'recall_macro',
            'accuracy': 'accuracy',
            'f1': 'f1_macro'
        },
        cv=cv,
        return_train_score=False
    )
    
    cv_results = {
        "Metric": [],
        "Mean Score": [],
        "Standard Deviation": []
    }

    for metric in scoring_metrics:
        mean_score = np.mean(cross_val_scores[f'test_{metric}'])
        std_score = np.std(cross_val_scores[f'test_{metric}'])
        cv_results["Metric"].append(metric)
        cv_results["Mean Score"].append(mean_score)
        cv_results["Standard Deviation"].append(std_score)

    # Convert to DataFrame for better visualization
    cv_results_df = pd.DataFrame(cv_results)

    print("\nCross-validation Results:")
    

    return cv_results_df

def load_pipeline(model_path):
    """Load a pickled pipeline from the specified path."""
    print(f'\n*** Loading pipeline from {model_path}***')
    return joblib.load(model_path)


def predict_with_pipeline(pipeline, X_test,params, y_test, categories, output_path,label_encoder_path, all_columns_test):
    """Use the loaded pipeline to make predictions and calculate metrics."""
    # Make predictions


    print('*** Predicting using pipeline ***\n')

    # print('*** Validating schema compatibility ***\n')
    # is_valid, error_messages, warning_messages = validate_schema_compatibility(pipeline, X_test, params['fields'], all_columns_test )
    
    # # Print warnings first (non-fatal)
    # if warning_messages:
    #     print('\n'.join(warning_messages))
    #     print()
    
    # # Print errors and raise exception if validation fails
    # if not is_valid:
    #     error_text = '\n'.join(error_messages)
    #     print(error_text)
    #     print("\n" + "=" * 80)
    #     print("VALIDATION FAILED: Cannot proceed with prediction.")
    #     print("Please ensure your test data schema matches the training schema.")
    #     print("=" * 80)
    #     raise ValueError("Schema validation failed. See error messages above for details.")
    
    # print("✓ Schema validation passed.\n")

    # embeddings = get_pooled_embeddings(target_df=X_test,output_path=output_path, params=params) if params.get('sentencesDatabasePath','')  else []
    if params.get('sentencesDatabasePath',''):
        embeddings, mean_dim, max_dim = get_pooled_embeddings(target_df=X_test, output_path=output_path, params=params, train_or_test='test')
    else:
        embeddings, mean_dim, max_dim = [], 0, 0 
    
    
    if len(embeddings) > 0:
        # Traverse to the embeddings transformer
        features = pipeline.named_steps['features']
        text_and_embedding = dict(features.transformer_list)['text_and_embedding']
        union = text_and_embedding.named_steps['union']
        for name, transformer in union.transformer_list:
            if name == 'embeddings_features':
                transformer.embeddings = embeddings
                print(f"Updated embeddings in pipeline with shape: {embeddings.shape}")
                break
   
    label_encoder = joblib.load(os.path.join(label_encoder_path, f"label_encoder.pkl") )

    y_pred = pipeline.predict(X_test)

    # Filter out entries with null categories in y_test
    valid_indices = y_test.notnull()
    X_test_valid = X_test[valid_indices]
    y_test_valid = y_test[valid_indices]



    if y_test_valid.empty:
        print("No valid entries in y_test to calculate performance metrics.")
    else:
        y_test_valid = label_encoder.transform(y_test_valid)
        y_pred_valid = pipeline.predict(X_test_valid)

        # Test on the testing set
        accuracy = accuracy_score(y_test_valid, y_pred_valid)
        precision = precision_score(y_test_valid, y_pred_valid, average='macro', zero_division=0)
        recall = recall_score(y_test_valid, y_pred_valid, average='macro')
        f1 = f1_score(y_test_valid, y_pred_valid, average='macro')



        try:
            # Get predicted probabilities
            y_pred_proba = pipeline.predict_proba(X_test_valid)
            # Get unique classes in test set
            unique_classes = np.unique(y_test_valid)
            all_classes = np.arange(len(label_encoder.classes_))  # All possible classes from training

            
            if len(unique_classes) > 1:  # Only calculate if we have at least 2 classes
                if len(unique_classes) == 2:  # Binary classification
                    # Create a mapping from the present classes to their positions in y_pred_proba
                    class_mapping = {c: np.where(all_classes == c)[0][0] for c in unique_classes}
                    
                    # Get the probability column for the larger class (usually 1 or 2)
                    positive_class = max(unique_classes)
                    prob_col_idx = class_mapping[positive_class]
                    
                    # print(f'Using class {label_encoder.classes_[positive_class]} as positive class for ROC-AUC calculation')
                    roc_auc = roc_auc_score(y_test_valid == positive_class, y_pred_proba[:, prob_col_idx])
                else:  # Multi-class classification
                    # Create binary labels for present classes only
                    y_test_bin = label_binarize(y_test_valid, classes=unique_classes)
                    y_pred_proba_filtered = y_pred_proba[:, unique_classes]
                    roc_auc = roc_auc_score(y_test_bin, y_pred_proba_filtered, multi_class='ovr', average='macro')
            else:
                print("Warning: Only one class present in test set. ROC-AUC score cannot be calculated.")
                roc_auc = None
                
        except Exception as e:
            print(f"Warning: Could not calculate ROC-AUC score. Error: {str(e)}")
            roc_auc = None

        print(f"\n*** Testing results ***:")
        print(f"Accuracy: {accuracy:.2f}")
        print(f"Precision: {precision:.2f}")
        print(f"Recall: {recall:.2f}")
        print(f"F1 Score: {f1:.2f}")
        if roc_auc is not None:
            print(f"ROC-AUC: {roc_auc:.2f}")


    try:
        class_probabilities = pipeline.predict_proba(X_test)
        class_names = label_encoder.inverse_transform(range(class_probabilities.shape[1]))
        prob_df = pd.DataFrame(class_probabilities, columns=[str(item) + '_probability' for item in class_names])
        
        prob_df['ED_ENC_NUM'] = X_test['ED_ENC_NUM'] 
        # prob_df['True Label'] = label_encoder.inverse_transform(y_test)
        prob_df['predicted_category'] = label_encoder.inverse_transform(y_pred)

        # Rearrange columns to make 'ED_ENC_NUM' the first
        # columns_order = ['ED_ENC_NUM'] + [col for col in prob_df.columns if col != 'ED_ENC_NUM']
        columns_order = ['ED_ENC_NUM', 'predicted_category'] + [col for col in prob_df.columns if col.endswith('_probability')]
        prob_df = prob_df[columns_order]        
        # print(prob_df)

        # Save output
        output_file = os.path.join(output_path, "output_classified.csv")
        print(f"Saving predictions to {output_file}")
        prob_df.to_csv(output_file, index=False)
        
    except AttributeError:
        print(f" does not support probability prediction.")
    



def update_parameters(default_params_path, best_params_path, output_path, classifier):
    
    """Creates a new PluginParameter file by combining
     the best hyperparameters that we get from GridSearch and DefaultPluginParametersGridSearch json files """ 
    # Load the default parameters

    print('\n*** Creating a new plugin parameter file ***\n')
    with open(default_params_path, 'r') as file:
        default_params = json.load(file)
    
    # Load the best parameters
    with open(best_params_path, 'r') as file:
        best_params = json.load(file)
    
    # print(best_params)
    # Update the default parameters with the best parameters
    for key, value in best_params.items():

        keys = key.split('__')
        keys[0] = keys[0].replace('features', 'tfidf')

        if len(keys) >= 3:
            if 'reducer' in keys:
                default_params['feature_selection']['truncated_svd'][keys[-1]] = value
            else:
                default_params[keys[0]][keys[-2]][keys[-1]] = value
        else:
            if 'classifier' in keys:
                default_params[keys[0]][classifier][keys[-1]] = value
    
    # Save the updated parameters back to the JSON file
    best_params_path = os.path.join(output_path, 'NewPluginParameters.json')
    with open(best_params_path, 'w') as file:
        json.dump(default_params, file, indent=4)
    print(f'*** Saved parameter file as [ NewPluginParameters.json ] at folder [ {output_path} ]\n')
    
    return default_params

def get_feature_names(pipeline, reducer=True):
    """Extracts feature name that goes into our pipeline"""
    feature_names = []
    # First, extract feature names from the FeatureUnion
    feature_union = pipeline.named_steps['features']
    
    for name, transformer in feature_union.transformer_list:
#        ## get all text features
        if name.startswith('text_features'):
            if reducer:
                text_feature_list = [name + item for item in list(transformer.named_steps['reducer'].get_feature_names_out())]
                feature_names += text_feature_list 
            else:
                for sname, stransformer in transformer.named_steps['text_feature_union'].transformer_list:
                    for vname, vtransformer in stransformer.named_steps['vectorizers'].transformer_list:
                        text_feature_list = [name + item for item in  list(vtransformer.get_feature_names_out())] 
                        feature_names += text_feature_list
        elif name == 'embeddings_features':
            n_dimensions = transformer.embeddings.shape[1]
            embedding_features = [f'{name}_dim_{i}' for i in range(n_dimensions)]
            print(f"{name}: {len(embedding_features)} dimensions")
            feature_names.extend(embedding_features)
            pass
        else:
            # print('yesss')
            ## Get all other features i.e numeric and categorical
            other_feature_list = [name + item for item in list(transformer[-1].get_feature_names_out()) ]
            feature_names += other_feature_list
    return feature_names




def combine_feature_importance(feature_dict):

    # print(feature_dict)
    # Separate features by category using startswith
    text_features = {k: v for k, v in feature_dict.items() if k.startswith('text_and_embedding')}
    numeric_features = {k: v for k, v in feature_dict.items() if k.startswith('numeric_features')}
    categorical_features = {k: v for k, v in feature_dict.items() if k.startswith('categorical_features')}
    embedding_features = {k: v for k, v in feature_dict.items() if k.startswith('embeddings_features')}
    
    # Calculate totals
    text_total = sum(text_features.values())
    numeric_total = sum(numeric_features.values())
    categorical_total = sum(categorical_features.values())
    embedding_total = sum(embedding_features.values())
    
    # Prepare output
    print('\n** FEATURE IMPORTANCES **\n')
    
    # Text features
    print('1. Text and Embedding Features')
    print(f'Total: {text_total:.4f}\n')
    
    # Numeric features
    print('2. Numeric Features')
    print(f'Total: {numeric_total:.4f}\n')
    print(f'{"Feature":<30} {"Importance":>10}')
    print('_' * 40)
    for key, value in sorted(numeric_features.items()):
        print(f'{key.split("numeric_features")[-1]:<30} {value:>10.4f}')
    print()
    
    # Categorical features
    print('3. Categorical Features')
    print(f'Total: {categorical_total:.4f}\n')
    print(f'{"Feature":<30} {"Importance":>10}')
    print('_' * 40)
    for key, value in sorted(categorical_features.items()):
        print(f'{key.split("categorical_features")[-1]:<30} {value:>10.4f}')
    print()
    
    # # Embedding features
    # print('4. Embedding Features')
    # print(f'Total: {embedding_total:.4f}\n')
    # if embedding_features:
    #     print(f'{"Feature":<30} {"Importance":>10}')
    #     print('_' * 40)

    #     print('Only showing top 20 embedding features')
    #     for key, value in sorted(embedding_features.items())[:20]:
    #         print(f'{key.split("embeddings_features")[-1]:<30} {value:>10.4f}')
    # else:
    #     print("No embedding features found")
    # print()
    
    # Print overall summary
    print('\n** SUMMARY OF FEATURE IMPORTANCE **')
    print('_' * 40)
    print(f'{"Feature Type":<20} {"Total Importance":>15} {"Percentage":>12}')
    print('_' * 40)
    total_importance = text_total + numeric_total + categorical_total + embedding_total
    if total_importance > 0:  # Avoid division by zero
        print(f'{"Text and Embedding":<20} {text_total:>15.4f} {(text_total/total_importance)*100:>11.2f}%')
        print(f'{"Numeric":<20} {numeric_total:>15.4f} {(numeric_total/total_importance)*100:>11.2f}%')
        print(f'{"Categorical":<20} {categorical_total:>15.4f} {(categorical_total/total_importance)*100:>11.2f}%')
        # print(f'{"Embeddings":<20} {embedding_total:>15.4f} {(embedding_total/total_importance)*100:>11.2f}%')
        print('_' * 40)
        print(f'{"Total":<20} {total_importance:>15.4f} {100:>11.2f}%')





def get_mean_and_max_embeddings(df,model, ed_enc_num,k, embed_dim):
   
    sent_mean_embedding = []        
    # find mean sentences
    smean = df[df['ED_ENC_NUM'] == ed_enc_num][:k]

    if len(smean):
        embeddings = model.encode(smean['Sentence'].tolist())
        negation = np.array(smean['NegationScore'].tolist())
        negation = np.expand_dims(negation, axis=1)

        embeddings = np.concatenate((embeddings, negation), axis=1)
    else:
        # if there are no embeddings 
        embeddings = np.zeros((k, embed_dim + 1))


    diff = k - embeddings.shape[0]
    additional_embeddings = np.zeros((diff, embed_dim + 1))
    embeddings = np.concatenate((embeddings, additional_embeddings), axis=0)

    return embeddings.ravel()



def get_pooled_embeddings(target_df, output_path, params, train_or_test):
    print("\n" + "=" * 80)
    print('Converting to embeddings')
    print( "=" * 80)
    start_time = time.time()
    model_name = params.get('sentencesllm')
    sentences_mean_pooling = params.get('sentencesMeanPooling', False)
    sentences_max = params.get('sentencesMax', False)
    k = params.get('sentencesNumberOfSimilar', 2)

    model = SentenceTransformer(model_name)

    included_ed_enc_num = target_df['ED_ENC_NUM'].to_list()
    df_to_concat = []
    if sentences_mean_pooling:
        sentences_mean_df = pd.read_csv(os.path.join(output_path, 'sentences_mean_output_file.csv'))
        sentences_mean_df = sentences_mean_df[sentences_mean_df['ED_ENC_NUM'].isin(included_ed_enc_num)]
        df_to_concat.append(sentences_mean_df)
    if sentences_max:
        sentences_max_df = pd.read_csv(os.path.join(output_path, 'sentences_max_output_file.csv'))
        sentences_max_df = sentences_max_df[sentences_max_df['ED_ENC_NUM'].isin(included_ed_enc_num)]
        df_to_concat.append(sentences_max_df)

    combined_df = pd.concat(df_to_concat, axis=0, ignore_index=True) 
    # print(combined_df)
    # combined_df = combined_df[combined_df['ED_ENC_NUM'].isin(included_ed_enc_num)]

    # print(combined_df) 
# Set ED_ENC_NUM as a categorical with the desired order
# Filter to only included ED_ENC_NUMs
    filtered_df = combined_df[combined_df['ED_ENC_NUM'].isin(included_ed_enc_num)]

    # Set ED_ENC_NUM as a categorical with the desired order
    filtered_df['ED_ENC_NUM'] = pd.Categorical(filtered_df['ED_ENC_NUM'], categories=included_ed_enc_num, ordered=True)

    # Sort by the categorical order
    filtered_df = filtered_df.sort_values('ED_ENC_NUM').reset_index(drop=True)
    filtered_df['_index_'] = range(len(filtered_df))
    # print('filtered_df\n', filtered_df)
    filtered_df = filtered_df.rename(columns={'triggering_input':'MatchedInputSentence'})
    filtered_df.to_csv(os.path.join(output_path, f'selected_sentences_{train_or_test}.csv'))

    embed_dim = len(model.encode(['Sample embedding'])[0])  # default dimension if no embeddings

    embeddings = []
    for index,row in target_df.iterrows():
        ed_enc_num = row['ED_ENC_NUM']
        embedding12 = get_mean_and_max_embeddings(sentences_mean_df,model, ed_enc_num,k, embed_dim) if sentences_mean_pooling else np.array([])
        embedding34 = get_mean_and_max_embeddings(sentences_max_df,model, ed_enc_num,k, embed_dim) if sentences_max else np.array([])
        mean_dim, max_dim = embedding12.shape[0], embedding34.shape[0]

        combined_embedding = np.concatenate((embedding12, embedding34))
        embeddings.append(combined_embedding)
        
    print('EMBEDDINGS SHAPE', np.array(embeddings).shape)

    
    return np.array(embeddings), mean_dim , max_dim



def cos_sim(one_embedding, list_of_embeddings):

    # Normalize the one embedding
    one_embedding_norm = one_embedding / one_embedding.norm()

    # Normalize the list of embeddings
    list_of_embeddings_norm = list_of_embeddings / list_of_embeddings.norm(dim=1, keepdim=True)

    # Compute cosine similarities (dot product of normalized vectors)
    cos_similarities = torch.mm(list_of_embeddings_norm, one_embedding_norm.unsqueeze(1)).squeeze(dim=1)

    return cos_similarities



def output_svd_dimension_report(pipeline, output_path, mean_dim, max_dim):

    try:

        features = pipeline.named_steps['features']
        text_and_embedding = None
        for name, transformer in features.transformer_list:
            if name == 'text_and_embedding':
                text_and_embedding = transformer
                break
        if text_and_embedding is None:
            print("No text_and_embedding branch found in pipeline.")
            print("Available feature branches:", [name for name, _ in features.transformer_list])
            return

        # Get input feature names to SVD
        union = text_and_embedding.named_steps['union']
        input_feature_names = []
        input_feature_origins = []
        feature_to_origin_map = {}  # Keep track of feature origins
        current_idx = 0

        for subname, subtransformer in union.transformer_list:
            if subname == 'text_feature_union':
                for tname, tpipe in subtransformer.transformer_list:
                    # print('Processing:', tname)
                    vect_union = tpipe.named_steps['vectorizers']
                    
                    # Get all features from vectorizers
                    column_features = []
                    column_origins = []
                    for vname, v in vect_union.transformer_list:
                        feats = v.get_feature_names_out()
                        column_features.extend(feats)
                        column_origins.extend([vname] * len(feats))
                        # print(f'{vname}: {len(feats)} features')

                    # Get the selected features from SelectKBest
                    select_k = tpipe.named_steps['select_k_best']
                    selected_indices = select_k.get_support(indices=True)
                    
                    # Only keep the selected features
                    selected_features = [column_features[i] for i in selected_indices]
                    selected_origins = [column_origins[i] for i in selected_indices]
                    
                    input_feature_names.extend(selected_features)
                    input_feature_origins.extend(selected_origins)
                    # print(f'After SelectKBest: {len(selected_features)} features')

            elif subname == 'embeddings_features':
                feats = subtransformer.get_feature_names_out()
                input_feature_names.extend(feats)
                # Assign origins based on the split
                input_feature_origins.extend(['SemanticSearchMean'] * mean_dim)
                input_feature_origins.extend(['SemanticSearchMax'] * max_dim)
                print(f'Embedding features: {len(feats)}')

        # Find SVD
        svd = None
        for step_name, step in text_and_embedding.named_steps.items():
            if isinstance(step, TruncatedSVD):
                svd = step
                print(f"Found SVD step as '{step_name}'")
                break

        # print(f"\nTotal features going into SVD: {len(input_feature_names)}")
        # print(f"SVD component shape: {svd.components_.shape}")
        
        # Verify dimensions match
        assert len(input_feature_names) == svd.components_.shape[1], (
            f"Mismatch between number of feature names ({len(input_feature_names)}) "
            f"and SVD input dimension ({svd.components_.shape[1]})"
        )

        # Create the report
        # rows = []
        # for dim_idx, component in enumerate(svd.components_):
        #     top_indices = np.argsort(np.abs(component))[::-1][:1]  # top 5
        #     for idx in top_indices:
        #         rows.append({
        #             "Dimension": dim_idx + 1,
        #             "Origin": input_feature_origins[idx],
        #             "Feature": input_feature_names[idx],
        #             "SVD Weight": component[idx]
        #         })

        # print(svd.components_)
        # breakpoint()
        abs_components = np.abs(svd.components_)
        max_dim_indices = abs_components.T.argmax(axis=1)  # shape: (n_features,)

        rows = []
        for feat_idx, (feature, origin) in enumerate(zip(input_feature_names, input_feature_origins)):
            dim_idx = max_dim_indices[feat_idx]
            svd_weight = svd.components_[dim_idx, feat_idx]
            rows.append({
                "_index_": feat_idx,
                "Token": feature,
                "Origin": origin,
                "Dim": dim_idx + 1,  # 1-based index for readability
                "SVD Weight": svd_weight
            })

        # Write to CSV
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(output_path, "svd_dimensions_report.csv"), index=False)
        print(f"\nSaved SVD dimension report to {os.path.join(output_path, 'svd_dimensions_report.csv')}")

    except Exception as e:
        print(f'Error: {e}')
        traceback.print_exc()

        # breakpoint()

# def output_selectkbest_features(pipeline, output_path):
#     """
#     Output details about features selected by SelectKBest, before SVD.
#     All features are saved together in one CSV file.
#     """
#     all_rows = []
#     feature_union = pipeline.named_steps['features']
#     for name, transformer in feature_union.transformer_list:
#         if name == 'text_and_embedding':
#             union = transformer.named_steps['union']
#             for subname, subtransformer in union.transformer_list:
#                 if subname == 'text_feature_union':
#                     for tname, tpipe in subtransformer.transformer_list:
#                         col_name = tname.replace('text_features_', '')
#                         vect_union = tpipe.named_steps['vectorizers']
#                         select_k = tpipe.named_steps['select_k_best']
#                         selected_indices = select_k.get_support(indices=True)
#                         scores = select_k.scores_[selected_indices]
#                         # Gather all features and their vectorizer origins
#                         all_features = []
#                         all_origins = []
#                         for vname, v in vect_union.transformer_list:
#                             feats = v.get_feature_names_out()
#                             all_features.extend(feats)
#                             all_origins.extend([vname] * len(feats))
#                         # Only keep selected
#                         selected_features = [all_features[i] for i in selected_indices]
#                         selected_origins = [all_origins[i] for i in selected_indices]
#                         # Collect rows
#                         for feature, origin, score in zip(selected_features, selected_origins, scores):
#                             all_rows.append({
#                                 'column': col_name,
#                                 'vectorizer': origin,
#                                 'feature': feature,
#                                 'score': score
#                             })
#                 elif subname == 'embeddings_features':
#                     # If you use SelectKBest on embeddings, do similar here
#                     pass
#     # Write all rows to a single CSV
#     df = pd.DataFrame(all_rows)
#     df.to_csv(os.path.join(output_path, "selectkbest_all_features.csv"), index=False)
#     print(f"\nSaved SelectKBest features to {os.path.join(output_path, 'selectkbest_all_features.csv')}")



def output_pipeline_html(pipeline, output_path):
    """
    Generate an HTML visualization of the pipeline and save it to a file.
    """
    html_content = estimator_html_repr(pipeline)
    
    # Create a complete HTML document
    full_html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Pipeline Visualization</title>
    <meta charset="utf-8">
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            background-color: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            text-align: center;
            margin-bottom: 30px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Pipeline Visualization</h1>
        {html_content}
    </div>
</body>
</html>
"""
    
    # Save to file
    html_file_path = os.path.join(output_path, "pipeline_visualization.html")
    with open(html_file_path, 'w', encoding='utf-8') as f:
        f.write(full_html)
    
    print(f"\nPipeline visualization saved to: {html_file_path}")
    print("Open this file in a web browser to view the interactive pipeline diagram.")

