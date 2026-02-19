import pandas as pd

#########################################################################################################################
## Schema Validation ##

def extract_expected_columns_from_pipeline(pipeline):
    """
    Extract expected column names and their types from a trained pipeline.
    
    Returns:
        dict: {
            'text_columns': list of text column names,
            'categorical_columns': list of categorical column names,
            'numeric_columns': list of numeric column names,
            'all_required_columns': set of all required column names
        }
    """
    expected_columns = {
        'text_columns': [],
        'categorical_columns': [],
        'numeric_columns': [],
        'all_required_columns': set()
    }
    
    try:
        # Access the FeatureUnion
        feature_union = pipeline.named_steps['features']
        
        for name, transformer in feature_union.transformer_list:
            if name == 'text_and_embedding':
                # Traverse into text_and_embedding -> union -> text_feature_union
                text_and_embedding = transformer
                if 'union' in text_and_embedding.named_steps:
                    union = text_and_embedding.named_steps['union']
                    for subname, subtransformer in union.transformer_list:
                        if subname == 'text_feature_union':
                            # Extract text column names from TextSelector
                            for tname, tpipe in subtransformer.transformer_list:
                                if 'text_selector' in tpipe.named_steps:
                                    text_selector = tpipe.named_steps['text_selector']
                                    if hasattr(text_selector, 'column_name'):
                                        col_name = text_selector.column_name
                                        expected_columns['text_columns'].append(col_name)
                                        expected_columns['all_required_columns'].add(col_name)
            
            elif name == 'numeric_features':
                # Extract numeric column names from NumericSelector
                if 'selector' in transformer.named_steps:
                    numeric_selector = transformer.named_steps['selector']
                    if hasattr(numeric_selector, 'columns'):
                        cols = numeric_selector.columns
                        if isinstance(cols, list):
                            expected_columns['numeric_columns'].extend(cols)
                            expected_columns['all_required_columns'].update(cols)
                        elif isinstance(cols, str):
                            expected_columns['numeric_columns'].append(cols)
                            expected_columns['all_required_columns'].add(cols)
            
            elif name == 'categorical_features':
                # Extract categorical column names from CategorySelector
                if 'selector' in transformer.named_steps:
                    category_selector = transformer.named_steps['selector']
                    if hasattr(category_selector, 'columns'):
                        cols = category_selector.columns
                        if isinstance(cols, list):
                            expected_columns['categorical_columns'].extend(cols)
                            expected_columns['all_required_columns'].update(cols)
                        elif isinstance(cols, str):
                            expected_columns['categorical_columns'].append(cols)
                            expected_columns['all_required_columns'].add(cols)
    
    except Exception as e:
        print(f"Warning: Could not fully extract expected columns from pipeline: {e}")
        import traceback
        traceback.print_exc()
    
    return expected_columns


def validate_schema_compatibility(pipeline, params):
    """
    Validate that the test data schema matches the pipeline's expected schema.
    
    Args:
        pipeline: The trained pipeline
        X_test: DataFrame with test data
        
    Returns:
        tuple: (is_valid: bool, error_messages: list, warning_messages: list)
    """
    error_messages = []
    warning_messages = []
    
    # Extract expected columns from pipeline
    expected_columns = extract_expected_columns_from_pipeline(pipeline)

    actual_columns = []
    # all_columns_test = {'text' : [], 'numeric' : [], 'categorical' : []}
    test_column_types = {}

    for field in params['fields']:
        actual_columns.append(field['name'])
        key = field['name']
        value = field['appType']
        test_column_types[key] = value

    # now add the columns from csv file to actual_columns as well as the test_column_types
    if params.get('pathToTestParametersCSV', ''):
            csv_df = pd.read_csv(params['pathToTestParametersCSV'], sep=';')
            csv_columns = [col for col in csv_df.columns if col.startswith('regex')]
            actual_columns.extend(csv_columns)
        
            for each_item in csv_columns:
                test_column_types[each_item] = 'Numeric'


    actual_columns = set(actual_columns)
    required_columns = expected_columns['all_required_columns']
    
    # Check for missing required columns
    missing_columns = required_columns - actual_columns
    if missing_columns:
        error_messages.append("=" * 80)
        error_messages.append("SCHEMA VALIDATION ERROR: Missing Required Columns")
        error_messages.append("=" * 80)
        error_messages.append(f"\nThe pipeline expects {len(missing_columns)} column(s) that are not present in the test data:\n")
        for col in sorted(missing_columns):
            col_type = "unknown"
            if col in expected_columns['text_columns']:
                col_type = "TEXT"
            elif col in expected_columns['categorical_columns']:
                col_type = "CATEGORICAL"
            elif col in expected_columns['numeric_columns']:
                col_type = "NUMERIC"
            error_messages.append(f"  - '{col}' (expected type: {col_type})")
        

    # Check for extra columns (warnings only)
    extra_columns = actual_columns - required_columns
    # Exclude common columns that are always present but not used by pipeline
    common_columns = {'ED_ENC_NUM', 'category', '_target_', 'Category'}
    extra_columns = extra_columns - common_columns
    
    # print('actual columns gg', actual_columns, '\n\nrequired columns', required_columns)
    # print('missing', missing_columns)    
    # print('extra columns', extra_columns)    
    if extra_columns:
        # warning_messages.append("=" * 80)
        # warning_messages.append("SCHEMA VALIDATION WARNING: Extra Columns Detected")
        # warning_messages.append("=" * 80)
        error_messages.append(f"\nThe test data contains {len(extra_columns)} column(s) that were not used during training:")
        for col in sorted(extra_columns):
            error_messages.append(f"  - '{col}'")
        # warning_messages.append("\nThese columns will be ignored during prediction.")
    

    type_mismatches = []
    
    # Create reverse mapping for easier lookup
    pipeline_column_types = {}
    for col in expected_columns['text_columns']:
        pipeline_column_types[col] = 'FreeText'
    for col in expected_columns['categorical_columns']:
        pipeline_column_types[col] = 'Category'
    for col in expected_columns['numeric_columns']:
        pipeline_column_types[col] = 'Numeric'

    for col in required_columns & actual_columns:
        if col in pipeline_column_types and col in test_column_types:
            pipeline_type = pipeline_column_types[col]
            test_type = test_column_types[col]
            
            # Define compatibility rules

            # adding this check because some FreeText columns might have transformed into Category
            if test_type == 'FreeText' and pipeline_type == 'Category':
                continue
            if pipeline_type != test_type:
                # Some type mismatches might be tolerable, others not
                severity = 'error'
                reason = "Type mismatch"
                
                # Specific compatibility checks
                if pipeline_type == 'numeric' and test_type == 'category':
                    # Numeric expected but categorical found - might be OK if categories are numeric-like
                    severity = 'warning'
                    reason = "Numeric expected but categorical found (may be converted)"
                elif pipeline_type == 'category' and test_type == 'numeric':
                    # Categorical expected but numeric found - might be OK
                    severity = 'warning'
                    reason = "Categorical expected but numeric found (may be converted)"
                elif pipeline_type == 'text' and test_type == 'category':
                    # Text expected but categorical found - could be problematic
                    severity = 'error'
                    reason = "Text expected but categorical found (cannot process categories as text)"
                elif pipeline_type == 'categorical' and test_type == 'text':
                    # Categorical expected but text found - problematic
                    severity = 'error'
                    reason = "Categorical expected but text found (text values may not match training categories)"
                
                type_mismatches.append({
                    'column': col,
                    'pipeline_type': pipeline_type,
                    'test_type': test_type,
                    'severity': severity,
                    'reason': reason
                })
        elif col not in test_column_types:
            # Column exists in test data but not defined in params_fields
            type_mismatches.append({
                'column': col,
                'pipeline_type': pipeline_column_types.get(col, 'unknown'),
                'test_type': 'undefined',
                'severity': 'warning',
                'reason': "Column not defined in PluginParameters fields"
            })
    
    # Report type mismatches
    if type_mismatches:
        error_messages.append("\n" + "=" * 80)
        error_messages.append("DATA TYPE VALIDATION")
        error_messages.append("=" * 80)
        
        # Group by severity
        errors = [tm for tm in type_mismatches if tm['severity'] == 'error']
        warnings = [tm for tm in type_mismatches if tm['severity'] == 'warning']
        
        if errors:
            error_messages.append(f"\nCRITICAL TYPE ERRORS ({len(errors)}):")
            error_messages.append(f"{'Column':<30} {'Pipeline Type':<15} {'Test Type':<15} {'Issue':<40}")
            error_messages.append("-" * 100)
            for tm in errors:
                error_messages.append(f"{tm['column']:<30} {tm['pipeline_type']:<15} {tm['test_type']:<15} {tm['reason']:<40}")
        
        if warnings:
            error_messages.append(f"\nTYPE WARNINGS ({len(warnings)}):")
            error_messages.append(f"{'Column':<30} {'Pipeline Type':<15} {'Test Type':<15} {'Note':<40}")
            error_messages.append("-" * 100)
            for tm in warnings:
                error_messages.append(f"{tm['column']:<30} {tm['pipeline_type']:<15} {tm['test_type']:<15} {tm['reason']:<40}")
    


    # Summary
    is_valid = len(missing_columns) == 0 and all(m.get('severity') != 'error' for m in type_mismatches)
    
    if not is_valid or warning_messages:
        summary = []
        summary.append("\n" + "=" * 80)
        summary.append("SCHEMA VALIDATION SUMMARY")
        summary.append("=" * 80)
        summary.append(f"\nRequired columns: {len(required_columns)}")
        summary.append(f"Found columns: {len(required_columns & actual_columns)}")
        summary.append(f"Missing columns: {len(missing_columns)}")
        summary.append(f"Extra columns: {len(extra_columns)}")
        summary.append(f"Type mismatches: {len([m for m in type_mismatches if m['severity'] == 'error'])}")
        summary.append("=" * 80)
        
        if not is_valid:
            error_messages.extend(summary)
        else:
            warning_messages.extend(summary)
    
    return is_valid, error_messages, warning_messages

def validate_schema(pipeline, params):

    try:

        print('*** Validating schema compatibility ***\n')
        is_valid, error_messages, warning_messages = validate_schema_compatibility(pipeline, params )
        
        # Print warnings first (non-fatal)
        if warning_messages:
            print('\n'.join(warning_messages))
            print()
        
        # Print errors and raise exception if validation fails
        if not is_valid:
            error_text = '\n'.join(error_messages)
            print(error_text)
            print("\n" + "=" * 80)
            print("VALIDATION FAILED: Cannot proceed with prediction.")
            print("Please ensure your test data schema matches the training schema.")
            print("=" * 80)
            raise ValueError("Schema validation failed. See error messages above for details.")
    except Exception as e:
        print(f'Error validating Schema. \n\nError Message: {e}\n\n')