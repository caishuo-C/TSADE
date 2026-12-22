from generic.data_provider.iterator import BasicIterator
from generic.tf_utils.evaluator import Evaluator
import numpy as np

class GuesserWrapper(object):

    def __init__(self, guesser, batchifier, tokenizer, listener):
        self.guesser = guesser
        self.batchifier = batchifier
        self.tokenizer = tokenizer
        self.listener = listener
        self.evaluator = None

    def initialize(self, sess):
        self.evaluator = Evaluator(self.guesser.get_sources(sess), self.guesser.scope_name)

    def find_object(self, sess, games):

        # the guesser may need to split the input
        iterator = BasicIterator(games,
                                 batch_size=len(games),
                                 batchifier=self.batchifier)

        # sample
        self.evaluator.process(sess, iterator, outputs=[], listener=self.listener, show_progress=False)
        results = self.listener.results()


        found_top5=[]
        found_top4=[]
        found_top3=[]
        found_top2=[]
        found_top1=[]


        # Update games
        new_games = []
        # for game in games:
        for game in games:

            res = results[game.dialogue_id]
            # print("--")
            # print(att)

            game.id_guess_object = res["id_guess_object"]
            game.user_data.get("softmax", []).append(res["softmax"])
            game.status = "success" if res["success"] else "failure"
            game.is_full_dialogue = True

            new_games.append(game)

            id_obj=np.array(list(res["softmax"].keys()))
            softmax_obj=list(res["softmax"].values())
            
            indices_top5=np.argsort(softmax_obj)[-min(5,len(softmax_obj)):]
            indices_top4=np.argsort(softmax_obj)[-min(4,len(softmax_obj)):]
            indices_top3=np.argsort(softmax_obj)[-min(3,len(softmax_obj)):]
            indices_top2=np.argsort(softmax_obj)[-min(2,len(softmax_obj)):]
            indices_top1=np.argsort(softmax_obj)[-min(1,len(softmax_obj)):]

            found_top5.append(game.object.id in id_obj[indices_top5])
            found_top4.append(game.object.id in id_obj[indices_top4])
            found_top3.append(game.object.id in id_obj[indices_top3])
            found_top2.append(game.object.id in id_obj[indices_top2])
            found_top1.append(game.object.id in id_obj[indices_top1])


        return new_games,found_top5,found_top4,found_top3,found_top2,found_top1
