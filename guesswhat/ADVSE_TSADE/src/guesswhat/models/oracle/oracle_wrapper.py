from generic.tf_utils.evaluator import Evaluator
from generic.data_provider.batchifier import BatchifierSplitMode
import copy
import numpy as np

class OracleWrapper(object):
    def __init__(self, oracle, batchifier, tokenizer):

        self.oracle = oracle
        self.evaluator = None

        self.tokenizer = tokenizer
        self.batchifier = batchifier

    def initialize(self, sess):
        self.evaluator = Evaluator(self.oracle.get_sources(sess), self.oracle.scope_name)

    def answer_question(self, sess, games):

        # create the training batch #TODO: hack -> to remove
        oracle_games = []
        if self.batchifier.split_mode == 1:
            for game in games:
                g = copy.copy(game)
                g.questions = [game.questions[-1]]
                g.question_ids = [game.question_ids[-1]]
                oracle_games.append(g)
        else:
            oracle_games = games
        

        batch = self.batchifier.apply(oracle_games, skip_targets=True)
        batch["is_training"] = False

        n_obj_list=[len(game.objects) for game in games]
        batch_size=len(games)
        questions_repeat=np.empty((0,batch['question'].shape[1]))
        seq_length_repeat=np.empty((0,))

        for b in range(batch_size):
            question_new=np.repeat(np.expand_dims(batch['question'][b], axis=0),n_obj_list[b],axis=0)
            questions_repeat=np.concatenate((questions_repeat,question_new),axis=0)
            seq_length_new=np.repeat(np.expand_dims(batch['seq_length'][b], axis=0),n_obj_list[b],axis=0)
            seq_length_repeat=np.concatenate((seq_length_repeat,seq_length_new),axis=0)

        batch['question']=questions_repeat
        batch['seq_length']=seq_length_repeat
        batch['category']=batch['category_allobj']
        batch['spatial']=batch['spatial_allobj']



        # Sample
        answers_index = self.evaluator.execute(sess, output=self.oracle.prediction, batch=batch)

        start=0
        answers_index_allobj=[]
        answers_index_tgt=[]
        for b,n_obj in enumerate(n_obj_list):
            answers_index_game=answers_index[start:start+n_obj]
            answers_index_tgt.append(answers_index_game[batch['tgt_idx'][b]])
            answers_index_allobj.append(answers_index_game)
            start+=n_obj



        # Update game
        new_games = []
        for game, answer in zip(games, answers_index_tgt):
            if not game.user_data["has_stop_token"]:  # stop adding answer if dialogue is over
                game.answers.append(self.tokenizer.decode_oracle_answer(answer, sparse=True))
            new_games.append(game)

        return new_games,answers_index_allobj
