
import traceback
import os
import sqlite3
import json
import re
import string

from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
import pandas as pd
from sentence_transformers import SentenceTransformer
from collections import defaultdict
import sqlite_vec
import spacy

nlp = spacy.load("en_core_web_sm")

# Negation function
def detect_negation_spacy(sentence):
    doc = nlp(sentence)
    for token in doc:
        if token.dep_ == "neg":  # Dependency label for negation
            return True
    return False

def ensure_ed_enc_num_index(db, table_name):
    db.execute(f'CREATE INDEX IF NOT EXISTS idx_{table_name}_ed_enc_num ON {table_name}(ED_ENC_NUM);')
    db.commit()

# Extract negation expressions
def extract_negation_expressions(sentence):
    doc = nlp(sentence)
    negation_expressions = [
        (token.text, token.head.text) for token in doc if token.dep_ == "neg"
    ]
    return negation_expressions

all_bert_models = [
    "dmis-lab/biobert-large-cased-v1.1-squad",
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
]

def score_all(
    input_file, llm_name, sentences_for_mean, k, query_file, output_path, column_name,train_or_test_path, train_or_test, qf=False
):
    print("Running score-all function")

    # load the negation model
    negation_model_name = "tum-nlp/NegBLEURT"
    # negation_tokenizer = AutoTokenizer.from_pretrained(negation_model_name)
    # negation_model = AutoModelForSequenceClassification.from_pretrained(
    #     negation_model_name
    # )
    model_name = llm_name

    ## We need some changes here for bert only models.
    if model_name in all_bert_models:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Loading the model from huggingface hub
        model = AutoModel.from_pretrained(model_name)
        query_embedding = apply_embedding(model, tokenizer, query).tolist()

    else:
        model = SentenceTransformer(model_name)
        # query_embedding = model.encode(query).tolist()

    # separate the columns from the command line arguments.
    all_columns = []
    for names in column_name.split(","):
        modified_names = "Sentences" + names.strip().replace("'", "")
        all_columns.append(modified_names)

    # Create the dataframe
    columns = [
        "ED_ENC_NUM",
        "Sentence",
        "cos_sim",
        "NegationScore",
        "StartPosition",
        "SentenceLength",
        "ColumnName",
        "triggering_input"
    ]

    output_df = pd.DataFrame(columns=columns)
    # DataFrame to store sentences with detected negations
    negation_df = pd.DataFrame(columns=["ED_ENC_NUM", "Sentence", "NegationExpression"])

    # score all for all the columns


    if not qf:
        mean_query_embedding = model.encode(sentences_for_mean, convert_to_tensor=True).mean(dim=0).tolist()
    else:
        with open(query_file, "r") as file:
            sentences = [line.strip() for line in file]
        embeddings = model.encode(sentences, convert_to_tensor=True)

    for each_column in all_columns:
        print(
            "Searching INDEX with column name: ", each_column.replace("Sentences", "")
        )
        if " " in each_column:
            modified_column_name = each_column.replace(" ", ".")
            sqlite_table_name = f'"{each_column}"'
        else:
            modified_column_name = each_column
            sqlite_table_name = each_column

        table_name = (
            re.sub(r"[{}]".format(re.escape(string.punctuation)), "_", llm_name)
            + modified_column_name
        )


        db = sqlite3.connect(input_file)
        db.enable_load_extension(True)
        # Create index for ED_ENC_NUM
        ensure_ed_enc_num_index(db, sqlite_table_name)
        # sqlite_vss.load(db)

        try:
            sqlite_vec.load(db)
        except Exception as e:
            print('ERROR: SQLITE_VEC NOT Supported!!!')
            exit()
        db.enable_load_extension(False)
        cursor = db.cursor()

        get_all_tables = db.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = get_all_tables.fetchall()

        tables = [x[0] for x in tables]

        if table_name not in tables:
            print(
                f"\nThe indexing for {table_name} has not been done therefore the {table_name} doesnot exist. Please do indexing and then try searching.\n"
            )
            return
        
        try:
            # conn = sqlite3.connect(input_file)
            # cursor = conn.cursor()
            # cursor.execute(f"SELECT DISTINCT ED_ENC_NUM from {sqlite_table_name};")
            # ed_enc_num_list = cursor.fetchall()
            # conn.close()
            conn = sqlite3.connect(train_or_test_path)
            cursor2 = conn.cursor()
            ensure_ed_enc_num_index(conn, train_or_test)
            cursor2.execute(f"SELECT DISTINCT ED_ENC_NUM from {train_or_test};")
            ed_enc_num_list = cursor2.fetchall()
            # print('ed_enc_num_list', ed_enc_num_list)
            conn.close()
        except Exception as e:
            print("Error", e)

        # Prepare sentences
        print("Total Number of ED_ENC_NUM ", len(ed_enc_num_list))

        combined_ed_enc_num = []
        for i, ed_enc_num in enumerate(ed_enc_num_list):
            print(f"Scoring {i + 1}/{len(ed_enc_num_list)} ED_ENC_NUM entry")
            try:
                # Get all relevant rowids for this ED_ENC_NUM in one go
                cursor = db.execute(f"SELECT ID, rowid FROM {sqlite_table_name} WHERE ED_ENC_NUM = ?", (str(ed_enc_num[0]),))
                id_rowid_map = {row[0]: row[1] for row in cursor.fetchall()}
                relevant_rowids = list(id_rowid_map.values())

                # print('row ids', relevant_rowids)
                if not relevant_rowids:
                    continue
                placeholders = ', '.join('?' for _ in relevant_rowids)
                combined_answer_ids = []

                if not qf:
                    # For SentencesMean
                    query_embedding = mean_query_embedding
                    answer_ids = db.execute(f'''
                        SELECT rowid, distance 
                        FROM {table_name} 
                        WHERE sample_embedding MATCH json(?) 
                        AND rowid IN ({placeholders}) 
                        LIMIT {k};
                    ''', (json.dumps(query_embedding), *relevant_rowids)).fetchall()
                        
                    for i in answer_ids:
                        combined_answer_ids.append( (*i,'input_mean'))
                else:
                    # For Sentences MAX
                    for idx,each_sentence in enumerate(sentences):
                        query_embedding = embeddings[idx].tolist()

                        print('this is k brooo', k)
                        print('this is k relevant row ids', relevant_rowids)
                        answer_ids = db.execute(f'''
                            SELECT rowid, distance 
                            FROM {table_name} 
                            WHERE sample_embedding MATCH json(?) 
                            AND rowid IN ({placeholders}) 
                            LIMIT {k};
                        ''', (json.dumps(query_embedding), *relevant_rowids)).fetchall()

                        for i in answer_ids:
                            combined_answer_ids.append( (*i,each_sentence))
                        if not answer_ids:
                            continue

                sorted_combined_ids = sorted(combined_answer_ids, key=lambda x: x[1]) 
                combined_ed_enc_num.extend(sorted_combined_ids[:k])
            
            except Exception as e:
                print("Traceback:")
                traceback.print_exc()
                print("Error !", e)

        # print('combined_ed_enc_num', combined_ed_enc_num)
        rowid_list = [i[0] for i in combined_ed_enc_num]
        unique_rowids = list(set(rowid_list))
        rowid_placeholders = ', '.join('?' for _ in unique_rowids)
        cursor = db.execute(
            f"SELECT t.Text, t.ED_ENC_NUM, t.id, t.Attributes FROM {sqlite_table_name} t WHERE t.rowid IN ({rowid_placeholders})",
            unique_rowids
        )
        rows = cursor.fetchall()
        rowid_to_row = {row[2]: row for row in rows}  # row[2] is id (assuming id == rowid)
        ordered_rows = [rowid_to_row[rid] for rid in rowid_list]


        for i,item in enumerate(ordered_rows):
            negation_score = 1 if detect_negation_spacy(item[0]) else 0
            json_text = json.loads(item[3])
            output_df.loc[len(output_df)] = [
                item[1],
                item[0],
                int(round(1 - combined_ed_enc_num[i][1], 6) * 1000000),
                negation_score,
                json_text['SentenceOffset'],
                json_text['SentenceLength'],
                sqlite_table_name.replace("Sentences", "").replace('"', ""),
                combined_ed_enc_num[i][2] 
            ]

        # print(output_df)

    db.close()
    # Create a new column with unique identifiers
    output_df["_index_"] = range(1, len(output_df) + 1)
    # Set the new column as the index
    output_df.set_index("_index_", inplace=True)
    output_df.to_csv(output_path)
