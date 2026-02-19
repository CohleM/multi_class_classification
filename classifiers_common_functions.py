import pandas as pd
import sqlite3
import pickle
import os
import logging

from text_processing_utils import *
import utils

'''Features'''
from sklearn.preprocessing import label_binarize

'''Classifiers'''
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier

'''Metrics/Evaluation'''
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix


'''Display'''
import warnings
warnings.filterwarnings('ignore')

#########################################################################################################################


def CallSGDClassifier(X,y,cat2label_mapping,parameter,temp_dir):

    """Run the linear classifiers with stchastic gradient descent training.

    Run a SGDClassifier model
    Gridsearch with 5-fold cross validation
    take best params from grid search
    Binarize the labels
    Learn to predict each class against the other
    save and load the model

    Parameters
    ----------
        X : dataframe
        y:  dataframe
        X_unseen : dataframe
        cat2label_mapping: dictionary
        parameter: dictionary
        temp_dir: string
    Returns
    -------
        model : SGD clasifier model that is also stored in temp)sir        
    """

    #Hyperparameter tuning
    #Gridsearch with 5-fold cross validation
    #Warning this can take a long time!!!

    #SGD
    loss =  parameter["SGDClassifier"]["loss_type"] #['log']
    penalty = parameter["SGDClassifier"]["penalty_list"] # ['l2','l1']
    alpha = parameter["SGDClassifier"]["alpha_constant_list"] #[1e-6, 1e-3, 1e-1, 1e0]
    max_iter = parameter["SGDClassifier"]["max_iter_list"] #[5, 1000, 10000]
    tol = [None] + parameter["SGDClassifier"]["stopping_criterion"] #[None, 1e-3]
    eta0 = parameter["SGDClassifier"]["learning_rate"] # [0.1, 0.001]
    random_state = [parameter["SGDClassifier"]["random_state_value"]] #[3]

    # Cross Validation
    cross_validation_parameter = parameter["GridSearchCV"]["cross_validation_parameter"]
    verbose_parameter = parameter["GridSearchCV"]["verbose_parameter"]
    n_jobs_parameter = parameter["GridSearchCV"]["n_jobs_value"]


    clf = SGDClassifier()

    params = dict(loss=loss,
                    penalty=penalty,
                    alpha=alpha,
                    max_iter=max_iter,
                    tol=tol,
                    random_state=random_state)

    gridsearch = GridSearchCV(clf,
                                params,
                                cv = cross_validation_parameter,
                                verbose = verbose_parameter,
                                n_jobs = n_jobs_parameter)

    sgd_best_model = gridsearch.fit(X, y)

    # take best params from grid search
    sgd_best_model = SGDClassifier(**sgd_best_model.best_params_)

    #Binarize the labels
    y_b = label_binarize(y, classes = list(cat2label_mapping.values()))
    n_classes = y_b.shape[1]

    #Learn to predict each class against the other
    sgd_classifier = OneVsRestClassifier(sgd_best_model)

    model = sgd_classifier.fit(X, y_b)
    

    return model

        
#########################################################################################################################

def CallRandomForestClassifier(X,y,cat2label_mapping,parameter,temp_dir): 

    """Run the Random Forest classifiers 

    Run a RandomForestClassifier model
    Gridsearch with 5-fold cross validation
    take best params from grid search
    Binarize the labels
    Learn to predict each class against the other
    save and load the model

    Parameters
    ----------
        X : dataframe
        y:  dataframe
        cat2label_mapping: dictionary
        parameter: dictionary
        temp_dir: string
    Returns
    -------
        model : SGD clasifier model that is also stored in temp)sir        
    """ 

    #RF
    bootstrap = [True, False]
    max_depth = parameter["RandomForestClassifier"]["max_depth"] + [None]
    max_features = parameter["RandomForestClassifier"]["max_features"] #['auto', 'sqrt']
    min_samples_leaf = parameter["RandomForestClassifier"]["min_samples_leaf"] #[1, 2, 4]
    min_samples_split = parameter["RandomForestClassifier"]["min_samples_split"] #[2, 5, 10]
    n_estimators = parameter["RandomForestClassifier"]["n_estimators"] #[800, 1400, 2000]
    random_state = parameter["RandomForestClassifier"]["random_state"] #[3]

    # Cross Validation
    cross_validation_parameter = parameter["GridSearchCV"]["cross_validation_parameter"]
    verbose_parameter = parameter["GridSearchCV"]["verbose_parameter"]
    n_jobs_parameter = parameter["GridSearchCV"]["n_jobs_value"]

    clf = RandomForestClassifier()

    params = dict(bootstrap = bootstrap,
                    max_depth = max_depth,
                    max_features = max_features,
                    min_samples_leaf = min_samples_leaf,
                    n_estimators = n_estimators,
                    random_state=random_state)

    gridsearch = GridSearchCV(clf,
                                params,
                                cv = cross_validation_parameter,
                                verbose = verbose_parameter,
                                n_jobs = n_jobs_parameter)

    rf_best_model = gridsearch.fit(X, y)
    rf_best_model = RandomForestClassifier(**rf_best_model.best_params_)

    # Learn to predict each class against the other
    rf_classifier = OneVsRestClassifier(rf_best_model)

    y_b = label_binarize(y, classes=list(cat2label_mapping.values()))
    model = rf_classifier.fit(X, y_b)

    return model


#########################################################################################################################

@utils.progress_wrapped(estimated_time=3000, tstep=30)
def CallClassifier(X,y,cat2label_mapping,parameter,temp_dir):

    """Run the chosen classifier 

    Parameters
    ----------
        X : dataframe
        y:  dataframe
        cat2label_mapping: dictionary
        parameter: dictionary
        temp_dir: string
    Returns
    -------
        model : SGD clasifier model that is also stored in temp)sir        
    """ 

    if parameter["classifier"] == "RandomForestClassifier":
        model = CallRandomForestClassifier(X,y,cat2label_mapping,parameter,temp_dir)
    elif parameter["classifier"] == "SGDClassifier":
        model = CallSGDClassifier(X,y,cat2label_mapping,parameter,temp_dir)
    else:
        logging.error('***** Classifier not found ********')
        model = None

    return model

#########################################################################################################################

def CallPredict(model,X_unseen,y_unseen,df_test,label2cat_mapping,parameter,temp_dir, output_dir):

    """Use the model to predict class probability 
        Writes the predicted probability to a csv file

    Parameters
    ----------
        X : dataframe
        X_unseen: dataframe
        df_test:  dataframe
        label2cat_mapping: dictionary
        parameter: dictionary
        temp_dir: string
    Returns
    -------
                
    """ 
    # predict probabilities
    y_score = model.predict_proba(X_unseen)
    df_score = pd.DataFrame(y_score)
    
    cat2label_mapping = {x:y for y, x in label2cat_mapping.items()}

        # merge predictions and test data
    df_test = df_test.join(df_score)

    ### Debug
    #print("************** MODEL SCORE ****************")
    #print(model.score(X_unseen, df_test['real_label'].values))

    ######### Debugging code
    df_test1 = df_test
    df_test1["Type"] = "Test"


    # print('hehegg', df_test[label2cat_mapping])

    # df_test["predicted_label"] = df_test[label2cat_mapping].idxmax(axis=1)

    #changed
    df_test["predicted_label"] = df_test[list(label2cat_mapping.keys())].idxmax(axis=1)
    df_test["predicted_category"] = df_test["predicted_label"].replace(label2cat_mapping)
    df_test = df_test.rename(columns = label2cat_mapping)
   

    columns = list(label2cat_mapping.values())
    for c in columns:
        df_test[c] = df_test[c]
        #df_test[c] = df_test[c].astype(int)

    #columns = ['ED_ENC_NUM',"real_category","real_label","predicted_label","predicted_category"] + columns
    columns = ['ED_ENC_NUM',"predicted_category"] + columns

    df_test[columns].to_csv(os.path.join(output_dir, 'output_classified.csv'), index=False)

    ## Debug
    #output_classifier_information(X_unseen, model, df_test1, label2cat_mapping, temp_dir)

    return


#########################################################################################################################

def output_classifier_information(X_unseen,model, df_test1, label2cat_mapping,temp_dir):
    
    #Output for debugging
    df_out = df_test1
    #Get predicted class
    df_out["predicted_label"] = df_out[label2cat_mapping].idxmax(axis=1)
    df_result = pd.DataFrame(confusion_matrix(df_out["real_label"], df_out["predicted_label"]))

    writer = pd.ExcelWriter(os.path.join(temp_dir,'train_test_out.xlsx'), engine='xlsxwriter')
    cols1 = ["Type","ED_ENC_NUM","content","clean_text","real_category","real_label","predicted_label"]
    cols2 = list(set(df_out.columns) - set(cols1))

    df_out[cols1+cols2].to_excel(writer,sheet_name="train_test_result",index=False)
    df_result.to_excel(writer,sheet_name="confusion_matrix", index=True)

    writer.save()



