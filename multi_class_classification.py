import argparse
import json
import os
from utils.data_utils import read_sqlite_data, load_parameters, score_with_query_file
from utils.model_utils import (

    train_with_grid_search,
    load_pipeline,
    predict_with_pipeline,
    get_pooled_embeddings,

)

from utils.validation import validate_schema
import time

from utils.environment_manager import save_environment_versions, check_environment_compatibility

def main():
    
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--database_path", required=True, help="Path to the SQLite database file")
    parser.add_argument("-p", "--params_path", required=True, help="Path to the PluginParameters.json file")
    parser.add_argument("-t", "--output_path", required=True, help="Path to the output folder")
    args = parser.parse_args()

    # Load PluginParameters.json
    with open(args.params_path, 'r') as f:
        params = json.load(f)
        numberOfDimensions = params.get('numberOfDimensions', 0)
        sentencesDatabasePath = params.get('sentencesDatabasePath', '')

            # After scoring get the embeddings and do Pooling.
            # get_pooled_embeddings()
    
    #exit
    # exit()
    # Determine the directory of the current script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Construct the path to DefaultPluginParameters.json

    # Check if we do GridSearch
    if params['GridSearch']:
        print('\n*** Implementing GridSearch, and using DefaultPluginParametersGridSearch.json ***')
        default_params_path = os.path.join(script_dir, 'DefaultPluginParametersGridSearch.json')
    else:
        print('\n*** Using DefaultPluginParameters.json ***')
        default_params_path = os.path.join(script_dir, 'DefaultPluginParameters.json')
    # Loading DefaultPluginParameters.json

    default_parameters = load_parameters(default_params_path)
    # print(default_parameters)
    default_parameters['feature_selection']['truncated_svd']['n_components'] = default_parameters['feature_selection']['truncated_svd'].pop('numberOfDimensions', None)
    if params['GridSearch']:
        # Changing the name of numberOfDimension to n_components, because later in pipeline we directly unpack key,value pairs and key n_components is expected.
        
        if numberOfDimensions and isinstance(default_parameters['feature_selection']['truncated_svd']['n_components'], list):
            n_components = default_parameters['feature_selection']['truncated_svd']['n_components']
            default_parameters['feature_selection']['truncated_svd']['n_components'] = n_components + [numberOfDimensions]
        else:
            default_parameters['feature_selection']['truncated_svd']['n_components'] = numberOfDimensions
    else:
        default_parameters['feature_selection']['truncated_svd']['n_components'] = numberOfDimensions

    # print(default_parameters)

    if params["trainOnly"]:
        # Train mode only
        # Read train data
        if sentencesDatabasePath:
            score_with_query_file(sentencesDatabasePath, params, output_path=args.output_path, train_or_test_path=args.database_path, train_or_test='TRAIN')

        train_df, categories,all_columns = read_sqlite_data(
            args.database_path,
            "TRAIN",
            params["multiCategories"],
            params['fields'],
            params.get('pathToTrainParametersCSV', '')
        )

        # print(train_df)
        # get_pooled_embeddings(train_df, args.output_path, params.get('sentencesllm',''), params.get('sentencesPooling','')) 
        train_with_grid_search(train_df, train_df['category'], default_parameters,numberOfDimensions, args.output_path,default_params_path,params,categories,all_columns, use_grid_search=params['GridSearch'] )

        # Save most important packages version to environment.txt file
        save_environment_versions(args.output_path)

    else:
        # If preTrainedClassifierDir is defined
        if params.get("preTrainedClassifierDir"):
            if sentencesDatabasePath:
                score_with_query_file(sentencesDatabasePath, params, output_path=args.output_path, train_or_test_path=args.database_path, train_or_test='TEST')


            # Before loading the pipeline check whether libraries' version match
            check_environment_compatibility(params["preTrainedClassifierDir"])
            # Loading the pipeline for later use
            loaded_pipeline = load_pipeline(os.path.join(params["preTrainedClassifierDir"], f"pipeline.pkl"))
            
            # validate schema
            validate_schema(loaded_pipeline, params)

            # Read test data
            test_df, categories,all_columns = read_sqlite_data(
                args.database_path,
                "TEST",
                params["multiCategories"],
                params['fields'],
                params.get('pathToTestParametersCSV','')
            )

            
            # print(test_df['text'])
            # Making predictions with the loaded pipeline

            # expected_columns = extract_expected_columns_from_pipeline(loaded_pipeline)
            # print('\n\n')
            # print('expected_columns', expected_columns)
            # print('\n\n')
            predictions = predict_with_pipeline(loaded_pipeline, test_df,params, test_df['category'], categories= categories, output_path=args.output_path, label_encoder_path=params["preTrainedClassifierDir"], all_columns_test=all_columns)

        
        else:
            # Train and predict
            print("*** Training and prediction mode... ***")

            if sentencesDatabasePath:
                score_with_query_file(sentencesDatabasePath, params, output_path=args.output_path, train_or_test_path=args.database_path, train_or_test='TRAIN')
                score_with_query_file(sentencesDatabasePath, params, output_path=args.output_path, train_or_test_path=args.database_path, train_or_test='TEST')
        

            # Read train data
            train_df, categories,all_columns_train = read_sqlite_data(
                args.database_path,
                "TRAIN",
                params["multiCategories"],
                params['fields'],
                params.get('pathToTrainParametersCSV', '')
            )
            
            # print('all columns train', all_columns_train, '\n', 'all columns test', all_columns_test)
            y_train = train_df['category']
            X_train = train_df.drop(columns='category')

            trained_pipeline = train_with_grid_search(X_train, y_train, default_parameters,numberOfDimensions, args.output_path,default_params_path,params,categories,all_columns_train, use_grid_search=params['GridSearch'] )

            
            # Loading the pipeline for later use
            loaded_pipeline = load_pipeline(os.path.join(args.output_path, f"pipeline.pkl"))

            # Making predictions with the loaded pipeline
            
            # do the validation here, before loading the data and doing any transformation
            validate_schema(loaded_pipeline, params)

            test_df, categories,all_columns_test = read_sqlite_data(
                args.database_path,
                "TEST",
                params["multiCategories"],
                params['fields'],
                params.get('pathToTestParametersCSV','')
            )
            predictions = predict_with_pipeline(loaded_pipeline, test_df, params, test_df['category'], categories= categories, output_path=args.output_path, label_encoder_path=args.output_path, all_columns_test=all_columns_test)
        


    
if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    print('TOTAL_TIME_TAKEN: ', end_time - start_time)