import sqlite3
import traceback
import pandas as pd
import numpy as np
import json
import subprocess
import time
from .semantic_search_score import score_all
# from .semantic_search_score_old import score_all
import os
def create_category_mapping(multi_categories):
    """
    Create mapping from raw labels to category names
    Example:
    Input: {
        "POS": [1],
        "NEG": [0]
    }
    Output: 
    - label_to_category: {0: "NEG", 1: "POS"}
    - categories: ["NEG", "POS"]
    """
    label_to_category = {}
    for category, labels in multi_categories.items():
        for label in labels:
            label_to_category[label] = category
    
    # Get unique categories in sorted order for consistency
    categories = multi_categories.keys()
    
    return label_to_category, categories

def map_labels_to_categories(labels, label_to_category):
    """Map numeric labels to category names"""
    return [label_to_category.get(label, None) for label in labels]


def separate_txt_and_cat_columns(df, columns):
    """Separates which column is text and categorical"""
    # Dictionary to store classifications
    text_columns, categorical_columns = [], []

    for column in columns:
        # Maximum length of the values in the column
        max_length = df[column].astype(str).str.len().max()

        # Number of distinct values in the column
        distinct_values = df[column].nunique()

        # Classification criteria
        if max_length < 16 and distinct_values <= 10:
            categorical_columns.append(column)
        else:
            text_columns.append(column)

    return text_columns, categorical_columns

def load_csv_data(csv_path):
    # Load features from csv file
    csv_df = pd.read_csv(csv_path, sep=';')
    columns = [columns for columns in csv_df.columns if columns.startswith('regex')]
    columns.append('ED_ENC_NUM') 
    csv_df = csv_df[columns] 

    return csv_df

def load_sqlite_data(database_path, train_or_test, params_fields):
    try:        
        conn = sqlite3.connect(database_path)
        df = pd.read_sql_query(f"SELECT * from {train_or_test}", conn)
        # train_df = pd.read_sql_query("SELECT ED_ENC_NUM, LOWER(NOTE_TEXT) AS text, Category as category from " + "TRAIN", conn)
        conn.close() 
        ## Keep only the columns mentioned in fields value 
        columns = [field['name'] for field in params_fields]
        df = df[columns]
        df = df.rename(columns={'Category': 'category'})

        # Check for null values in the 'category' column and remove those entries
        if train_or_test == 'TRAIN': 
            if df['category'].isnull().any():
                print("\n *** Warning: Some entries have null values in the 'Category' column in trainig data. These entries will be removed. ***")
                df = df.dropna(subset=['category'])
        return df 
    except Exception as e:
        print("\n" + "=" * 80)
        print('\nError While loading the data, please check if parameters in the PluginParameters.json\nfile are consistent with the Database Columns \n\nError Message:',e)
        print("\n" + "=" * 80)
 

def read_sqlite_data(database_path,train_or_test, multi_categories, params_fields, csv_path):
    """Read and preprocess data from SQLite database"""
    label_to_category, categories = create_category_mapping(multi_categories)

    # Read data
    try:
        # Load data from sqlite file
        df = load_sqlite_data(database_path, train_or_test, params_fields)

        if csv_path != '':
            # Load data from csv file
            csv_df = load_csv_data(csv_path)
            # Merge the both the df
            df = df.merge(csv_df, on='ED_ENC_NUM', how='left')
        
    except Exception as e:
        # print(f'Error \n {e}')
        df = pd.DataFrame()


    
    # Handle missing values
    try:

        if not df.empty:
            # Fill text columns with empty string
            text_columns = [col['name'] for col in params_fields if col['appType'] == 'FreeText' and col['name'] in df.columns]
            text_columns, category_columns = separate_txt_and_cat_columns(df,text_columns) # separate text and categorical columns.
            
            df[text_columns] = df[text_columns].fillna("")

            # Fill numeric columns with 0 or mean/median
            numeric_columns = [col['name'] for col in params_fields if col['appType'] == 'Numeric' and col['name'] in df.columns]
            df[numeric_columns] = df[numeric_columns].astype(float).fillna(0)  # or df[numeric_columns].fillna(df[numeric_columns].mean())

            # print('numeric_columns', numeric_columns)
            # Fill categorical columns with 'Unknown'
            category_columns += [col['name'] for col in params_fields if col['appType'] == 'Category' and col['name'] in df.columns]
            df[category_columns] = df[category_columns].fillna("Unknown")

            # print(text_columns, category_columns, numeric_columns)

            all_columns = {'text': text_columns, 'categorical' : category_columns, 'numeric': numeric_columns}
            # print('all_columns', all_columns)
    except Exception as e:
        print("\n" + "=" * 80)
        print('\nError While loading the data, please check if parameters and types defined in the PluginParameters.json\nfile are consistent with the Database Columns \n\nError Message:',e)
        print("\n" + "=" * 80)
    # Map numeric labels to categories in training data
    if not df.empty and "category" in df.columns:
        df["category"] = map_labels_to_categories(df["category"], label_to_category)
    return df, categories,all_columns 




def load_parameters(json_path):
    """Load parameters from a JSON file and reduce single-element lists."""
    with open(json_path, 'r') as f:
        params = json.load(f)
    
    # Reduce single-element lists to their single value
    def reduce_single_element_lists(d):
        for key, value in d.items():
            if isinstance(value, list) and len(value) == 1:
                d[key] = value[0]
            elif isinstance(value, dict):
                reduce_single_element_lists(value)
        return d
    
    params = reduce_single_element_lists(params)
    return params

import importlib.util

def import_function_from_file(filepath, function_name):
    # Load the module from the file
    spec = importlib.util.spec_from_file_location("module.name", filepath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Retrieve the function
    if hasattr(module, function_name):
        return getattr(module, function_name)
    else:
        raise AttributeError(f"Function '{function_name}' not found in {filepath}")



def score_with_query_file(sentencesDatabasePath, params, output_path, train_or_test_path, train_or_test):
    k = params.get('sentencesNumberOfSimilar', 0)
    llm = params.get('sentencesllm', 'sentence-transformers/all-MiniLM-L6-v2')
    sentences = params.get('sentences', '')

    
    sentencesMax = params.get('sentencesMax', False)
    sentencesMeanPooling = params.get('sentencesMeanPooling', False)

    if sentencesMax:
        print('-'*40)
        print('EMBEDDING CALCULATION FOR SENTENCES MAX')
        print('-'*40)
        # semantic_search_file = params.get('pathToSemanticSearch')
        # output_path = os.path.normpath(output_path)
        query_file_path = os.path.join(output_path, "query_file.txt")
        output_path_dir = os.path.join(output_path, "sentences_max_output_file.csv")

        print('score with query file', k, sentences, output_path_dir)
        with open(query_file_path, "w") as file:
            for item in sentences:
                file.write(f"{item}\n")


        
        try:
            # score_all = import_function_from_file(semantic_search_file, "score_all")
            # Call the function
            start_time = time.time()
            score_all(
                input_file=sentencesDatabasePath, llm_name=llm, sentences_for_mean="", k=k, query_file=query_file_path, output_path=output_path_dir, column_name="NOTE_TEXT",train_or_test_path=train_or_test_path,train_or_test=train_or_test, qf=True
            )
            end_time = time.time()
            print('-'*40)
            print('TIME TAKEN FOR SENTENCES MAX', end_time - start_time)
            print('-'*40)
 

            # After scoring, convert the 
        except Exception as e:
            print(f"Error: {e}")
        
    if sentencesMeanPooling:
        print('-'*40)
        print('EMBEDDING CALCULATION FOR SENTENCES MEAN')
        print('-'*40)
        try:
            # score_all = import_function_from_file(semantic_search_file, "score_all")
            # Call the function
            output_path_dir = os.path.join(output_path, "sentences_mean_output_file.csv") 
            start_time = time.time()
            score_all(
                input_file=sentencesDatabasePath, llm_name=llm, sentences_for_mean=sentences, k=k, query_file='', output_path=output_path_dir, column_name="NOTE_TEXT",train_or_test_path=train_or_test_path,train_or_test=train_or_test, qf=False
            )
            end_time = time.time()
            print('-'*40)
            print('TIME TAKEN FOR SENTENCES MEAN', end_time - start_time)
            print('-'*40)
 
            # After scoring, convert the 
        except Exception as e:
            print(f"Error: {e}")
            traceback.print_exc()


#   "pathToTrainParametersCSV": "/Users/cohlem/projects/Freelance/Landschaft/NewMultiClass2/nf/n_tt1/trainingRegEx.csv",