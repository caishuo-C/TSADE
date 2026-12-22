import numpy as np

from generic.tf_utils.evaluator import Evaluator
import tensorflow as tf

class GuesserWrapper(object):

    def __init__(self, guesser):
        self.guesser = guesser
        self.evaluator = None

    def initialize(self, sess):
        self.evaluator = Evaluator(self.guesser.get_sources(sess), self.guesser.scope_name)

    def find_object(self, sess, dialogues, seq_length, game_data):
        game_data["dialogues"] = dialogues
        game_data["seq_length"] = seq_length

        # sample
        selected_object, softmax = self.evaluator.execute(sess, output=[self.guesser.selected_object, self.guesser.softmax], batch=game_data)

        found = (selected_object == game_data["targets_index"])

        #计算top5
        indices_top10=np.argsort(softmax)[:,-10:]
        indices_top9=np.argsort(softmax)[:,-9:]
        indices_top8=np.argsort(softmax)[:,-8:]
        indices_top7=np.argsort(softmax)[:,-7:]
        indices_top6=np.argsort(softmax)[:,-6:]
        indices_top5=np.argsort(softmax)[:,-5:]
        indices_top4=np.argsort(softmax)[:,-4:]
        indices_top3=np.argsort(softmax)[:,-3:]
        indices_top2=np.argsort(softmax)[:,-2:]
        indices_top1=np.argsort(softmax)[:,-1:]
        found_top10=[]
        found_top9=[]
        found_top8=[]
        found_top7=[]
        found_top6=[]
        found_top5=[]
        found_top4=[]
        found_top3=[]
        found_top2=[]
        found_top1=[]
        for b in range(len(game_data["targets_index"])):
            found_top10.append(game_data["targets_index"][b] in indices_top10[b])
            found_top9.append(game_data["targets_index"][b] in indices_top9[b])
            found_top8.append(game_data["targets_index"][b] in indices_top8[b])
            found_top7.append(game_data["targets_index"][b] in indices_top7[b])
            found_top6.append(game_data["targets_index"][b] in indices_top6[b])
            found_top5.append(game_data["targets_index"][b] in indices_top5[b])
            found_top4.append(game_data["targets_index"][b] in indices_top4[b])
            found_top3.append(game_data["targets_index"][b] in indices_top3[b])
            found_top2.append(game_data["targets_index"][b] in indices_top2[b])
            found_top1.append(game_data["targets_index"][b] in indices_top1[b])
        
        return found, softmax, selected_object,found_top10,found_top9,found_top8,found_top7\
                 ,found_top6,found_top5,found_top4,found_top3,found_top2,found_top1


class GuesserUserWrapper(object):

    def __init__(self, tokenizer, img_raw_dir=None):
        self.tokenizer = tokenizer
        self.img_raw_dir = img_raw_dir

    def initialize(self, sess):
        pass

    def find_object(self, _, dialogues, __, game_data):

        # Step 1 : Display dialogue and objects
        print()
        print("Final dialogue:")
        qas = self.tokenizer.split_questions(dialogues[0])
        for qa in qas:
            print(" -",  self.tokenizer.decode(qa))

        print()
        print("Select one of the following objects")
        game = game_data["raw"][0]
        objects = game.objects
        for i, obj in enumerate(objects):
            print(" -", i, obj.category, "\t", obj.bbox)

        # Step 2 : Ask for guess
        while True:
            selected_object = input('What is your guess id? (S)how image. -->  ')

            if selected_object == "S" or selected_object.lower() == "show":
                game.show(self.img_raw_dir, display_index=True)

            elif 0 <= int(selected_object) < len(objects):
                break

        # Step 3 : Check guess
        found = (selected_object == game_data["targets_index"])
        softmax = np.zeros(len(objects))
        softmax[selected_object] = 1

        if found:
            print("Success!")
        else:
            print("Failure :(")
            print("The correct object was: {}".format(game_data["targets_index"][0]))

        print()

        return [found], [softmax], [selected_object]
