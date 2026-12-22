
from generic.tf_utils.evaluator import Evaluator
import tensorflow as tf
import numpy as np

class OracleWrapper(object):
    def __init__(self, oracle, tokenizer):

        self.oracle = oracle
        self.evaluator = None
        self.tokenizer = tokenizer


    def initialize(self, sess):
        self.evaluator = Evaluator(self.oracle.get_sources(sess), self.oracle.scope_name)


    def answer_question(self, sess, question, seq_length, game_data):

        # game_data["question"] = question
        # game_data["seq_length"] = seq_length

        # # convert dico name to fit oracle constraint
        # game_data["category"] = game_data.get("targets_category", None)
        # game_data["spatial"] = game_data.get("targets_spatial", None)

        # # sample
        # answers_indices = self.evaluator.execute(sess, output=self.oracle.best_pred, batch=game_data)

        batch_size=question.shape[0]
        n_obj=game_data["obj_cats"].shape[1]
        #重复多个问题
        question=np.repeat(question,n_obj,axis=0)
        seq_length=np.repeat(seq_length,n_obj,axis=0)

        game_data["question"] = question
        game_data["seq_length"] = seq_length

        category=game_data.get("obj_cats", None)
        spatial=game_data.get("obj_spats", None)
        category=np.reshape(category,(-1,))
        spatial=np.reshape(spatial,(-1,spatial.shape[2]))
        game_data["category"] = category
        game_data["spatial"] = spatial

        targets_index=game_data.get("targets_index", None)

        answers_all_obj_indices = self.evaluator.execute(sess, output=self.oracle.best_pred, batch=game_data)

        answers_all_obj_indices=np.reshape(answers_all_obj_indices,(batch_size,-1))
        tgt_answers_indices=answers_all_obj_indices[np.arange(batch_size),targets_index]

        # Decode the answers token  ['<yes>', '<no>', '<n/a>'] WARNING magic order... TODO move this order into tokenizer
        answer_dico = [self.tokenizer.yes_token, self.tokenizer.no_token, self.tokenizer.non_applicable_token]
        answers = [answer_dico[a] for a in tgt_answers_indices]  # turn indices into tokenizer_id
        answers_all_obj=[[answer_dico[a] for a in alist] for alist in answers_all_obj_indices]

        return answers,answers_all_obj






class OracleUserWrapper(object):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def initialize(self, sess):
        pass


    def answer_question(self, sess, question, **_):

        # Discard question if it contains the stop dialogue token
        if self.tokenizer.stop_dialogue in question[0]:
            return [self.tokenizer.non_applicable_token]

        print()
        print("Q :", self.tokenizer.decode(question[0]))

        while True:
            answer = input('A (Yes,No,N/A): ').lower()
            if answer == "y" or answer == "yes":
                token = self.tokenizer.yes_token
                break

            elif answer == "n" or answer == "no":
                token = self.tokenizer.no_token
                break

            elif answer == "na" or answer == "n/a" or answer == "not applicable":
                token = self.tokenizer.non_applicable_token
                break

            else:
                print("Invalid answer...")

        return [token]