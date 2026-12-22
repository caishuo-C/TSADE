from tqdm import tqdm
import numpy as np
import math

from guesswhat.models.looper.tools import clear_after_stop_dialogue, list_to_padded_tokens

import logging
import sys

class BasicLooper(object):
    def __init__(self, config, oracle_wrapper, qgen_wrapper, guesser_wrapper, tokenizer, batch_size):
        self.storage = []

        self.tokenizer = tokenizer
        self.batch_size = batch_size

        self.max_no_question = config['loop']['max_question']
        self.max_depth = config['loop']['max_depth']
        self.k_best = config['loop']['beam_k_best']

        self.oracle = oracle_wrapper
        self.guesser = guesser_wrapper
        self.qgen = qgen_wrapper

    def process(self, sess, iterator, mode, optimizer=list(), store_games=True):

        # initialize the wrapper
        self.qgen.initialize(sess)
        self.oracle.initialize(sess)
        self.guesser.initialize(sess)

        self.storage = []
        score, total_elem = 0, 0
        score_0r=0
        score_top10=0
        score_top9=0
        score_top8=0
        score_top7=0
        score_top6=0
        score_top5=0
        score_top4=0
        score_top3=0
        score_top2=0
        score_top1=0

        #统计每一轮真正0r的question占比
        div_rate_every_turn=np.zeros(self.max_no_question)
        score_reward_every_turn=np.zeros(self.max_no_question)

        batch=0
        for game_data in tqdm(iterator):
            batch+=1
            # if batch==iterator.n_batches:
            #     print(1)
            # initialize the dialogue
            full_dialogues = [np.array([self.tokenizer.start_token]) for _ in range(self.batch_size)]
            prev_answers = full_dialogues

            prob_objects = []

            no_elem = len(game_data["raw"])
            total_elem += no_elem

            # Step 1: generate question/answer
            self.qgen.reset(batch_size=no_elem)

            #记录二分情况
            n_obj=game_data['obj_cats'].shape[1]
            last_turn_candidate_obj=[np.arange(n_obj) for _ in range(self.batch_size)]
            targets_index=game_data.get("targets_index", None)
            cum_rewards_all_turn = [np.array([1]) for _ in range(self.batch_size)]
            
            # reward-二分-对话level
            reward_dialogue=[[] for _ in range(self.batch_size)]
            cum_reward_dialogue=np.zeros(self.batch_size)
            reward_dialogue_orig=[[] for _ in range(self.batch_size)]
            cum_reward_dialogue_orig=np.zeros(self.batch_size)

            #记录candidate范围缩小情况
            rewards_candidate_scope=[[] for _ in range(self.batch_size)]
            rewards_candidate_scope_final=np.zeros(self.batch_size)

            for no_question in range(self.max_no_question):

                # Step 1.1: Generate new question
                padded_questions, questions, seq_length = \
                    self.qgen.sample_next_question(sess, prev_answers, game_data=game_data, mode=mode)

                # Step 1.2: Answer the question
                answers,answers_all_obj = self.oracle.answer_question(sess,
                                                      question=padded_questions,
                                                      seq_length=seq_length,
                                                      game_data=game_data)

                #将reward和question对应
                answers_all_obj=np.array(answers_all_obj)
                rewards_now_turn = [np.ones_like(questions[b], dtype=np.float32) for b in range(self.batch_size)]

                for b in range(self.batch_size):
                    # if b==27:
                    #     print(1)

                    #计算当前轮candidate数量和目标数量
                    count_last_turn_candidate_obj=last_turn_candidate_obj[b].shape[0]
                    count_goal=max(1,math.ceil(count_last_turn_candidate_obj/2))
                    
                    #计算reward并累加
                    count = max(np.count_nonzero(answers_all_obj[b][last_turn_candidate_obj[b]] == 5),\
                                np.count_nonzero(answers_all_obj[b][last_turn_candidate_obj[b]] == 6))
                    score_reward=1-abs(count-count_goal)/count_goal
                    # rewards_now_turn[b]*=score_reward*(0.1*(1-no_question/self.max_no_question)+0.9*(count_goal/(n_obj/2)))
                    rewards_now_turn[b]*=score_reward*(1)
                    cum_rewards_all_turn[b] = np.concatenate((cum_rewards_all_turn[b], rewards_now_turn[b], [0]))

                    if score_reward==1:
                        div_rate_every_turn[no_question]+=1
                        # cum_reward_dialogue[b]+=score_reward

                    #计算每轮二分分数
                    score_reward_every_turn[no_question]+=score_reward

                    #计算reward-二分-对话level
                    # reward_dialogue[b].append(score_reward*(0.1*(1-no_question/self.max_no_question)+0.9*(count_goal/(n_obj/2))))
                    reward_dialogue[b].append(score_reward*(1))
                    reward_dialogue_orig[b].append(score_reward)

                    #过滤candidate
                    find_same_ans_tgt=answers_all_obj[b]==answers_all_obj[b][targets_index[b]]
                    # if len(np.nonzero(find_same_ans_tgt)[0])==0:
                    #     print(2)
                    last_turn_candidate_obj[b]=np.intersect1d(np.nonzero(find_same_ans_tgt)[0], last_turn_candidate_obj[b])
                    if targets_index[b] not in last_turn_candidate_obj[b]:
                        print('在过滤candidate时出现漏掉target的情况')
                        print(game_data,b)
                        sys.exit()
                        

                    #计算candidate范围缩小情况的分数
                    reward_candidate_scope=1-(len(last_turn_candidate_obj[b])-1)/(n_obj-1)
                    # if reward_candidate_scope>1:
                    #     print(reward_candidate_scope)
                    # if rewards_candidate_scope[b] and reward_candidate_scope<rewards_candidate_scope[b][-1]:
                    #     print(reward_candidate_scope,rewards_candidate_scope[b][-1])
                    rewards_candidate_scope[b].append(reward_candidate_scope)


                # Step 1.3: store the full dialogues
                for i in range(self.batch_size):
                    full_dialogues[i] = np.concatenate((full_dialogues[i], questions[i], [answers[i]]))
                    
                # Step 1.4 set new input tokens
                prev_answers = [[a]for a in answers]

                # Step 1.5 Compute the probability of finding the object after each turn
                if store_games:
                    padded_dialogue, seq_length = list_to_padded_tokens(full_dialogues, self.tokenizer)
                    _, softmax, _,_,_,_,_,_,_,_,_,_,_ = self.guesser.find_object(sess, padded_dialogue, seq_length, game_data)
                    prob_objects.append(softmax)

                # Step 1.6 Check if all dialogues are stopped
                has_stop = True
                for d in full_dialogues:
                    has_stop &= self.tokenizer.stop_dialogue in d
                if has_stop:
                    break

            # Step 2 : clear question after <stop_dialogue>
            full_dialogues, _ ,turn_actual= clear_after_stop_dialogue(full_dialogues, self.tokenizer)
            padded_dialogue, seq_length = list_to_padded_tokens(full_dialogues, self.tokenizer)

            #后处理reward
            for b in range(self.batch_size):
                if full_dialogues[b]==[]:
                    cum_rewards_all_turn[b]=[]
                else: 
                    cum_rewards_all_turn[b]=cum_rewards_all_turn[b][np.arange(full_dialogues[b].shape[0])]
                
                #只计算stop前的句子的reward
                if turn_actual[b]!=0:
                    cum_reward_dialogue[b]+=np.mean(reward_dialogue[b][:turn_actual[b]])
                    cum_reward_dialogue_orig[b]+=np.mean(reward_dialogue_orig[b][:turn_actual[b]])

                    #只依据stop时的candidate范围分数
                    rewards_candidate_scope_final[b]=rewards_candidate_scope[b][turn_actual[b]-1]

            
            padded_cum_rewards_all_turn, _ = list_to_padded_tokens(cum_rewards_all_turn, self.tokenizer,dtype=np.float32)

                

            # Step 3 : Find the object
            found_object, _, id_guess_objects,found_top10,found_top9,found_top8,found_top7\
                 ,found_top6,found_top5,found_top4,found_top3,found_top2,found_top1 = self.guesser.find_object(sess, padded_dialogue, seq_length, game_data)
            score += np.sum(found_object)
            score_top10 += np.sum(found_top10)
            score_top9 += np.sum(found_top9)
            score_top8 += np.sum(found_top8)
            score_top7 += np.sum(found_top7)
            score_top6 += np.sum(found_top6)
            score_top5 += np.sum(found_top5)
            score_top4 += np.sum(found_top4)
            score_top3 += np.sum(found_top3)
            score_top2 += np.sum(found_top2)
            score_top1 += np.sum(found_top1)

            #计算score_0r的得分
            score_0r+=np.sum(cum_reward_dialogue_orig)

            if store_games:
                prob_objects = np.transpose(prob_objects, axes=[1,0,2])
                for i, (d, g, t, f, go, po) in enumerate(zip(full_dialogues, game_data["raw"], game_data["targets_index"], found_object, id_guess_objects, prob_objects)):

                    self.storage.append({"dialogue": d,
                                         "game": g,
                                         "object_id": g.objects[t].id,
                                         "success": f,
                                         "guess_object_id": g.objects[go].id,
                                         "prob_objects" : po} )

            if len(optimizer) > 0:
                final_reward = found_object + 0  # +1 if found otherwise 0
                
                #乘上candidate范围分数
                rewards_candidate_scope_final=np.multiply(final_reward,rewards_candidate_scope_final)
                
                # final_reward=rewards_candidate_scope_final

                #乘上dialogue分数
                # cum_reward_dialogue=np.multiply(final_reward,cum_reward_dialogue)

                final_reward=final_reward*5+rewards_candidate_scope_final*0.7

                #计算reward-以找到target为奖励
                cum_rewards_find_obj = np.zeros_like(padded_dialogue, dtype=np.float32)
                for i, (end_of_dialogue, r) in enumerate(zip(seq_length, final_reward)):
                    cum_rewards_find_obj[i, :(end_of_dialogue - 1)] = r  # gamma = 1

                #计算reward-二分-对话level
                # cum_reward_dialogue/=self.max_no_question
                cum_reward_dialogue_final = np.zeros_like(padded_dialogue, dtype=np.float32)
                for i, (end_of_dialogue, r) in enumerate(zip(seq_length, cum_reward_dialogue)):
                    cum_reward_dialogue_final[i, :(end_of_dialogue - 1)] = r  # gamma = 1



                #合并两个reward
                # padded_cum_rewards_final=padded_cum_rewards_all_turn*0.5+cum_rewards_find_obj*0.5
                padded_cum_rewards_final=cum_reward_dialogue_final*0.8+cum_rewards_find_obj

                self.apply_policy_gradient(sess,
                                        #    final_reward=final_reward,
                                           cum_rewards=padded_cum_rewards_final,
                                           padded_dialogue=padded_dialogue,
                                           seq_length=seq_length,
                                           game_data=game_data,
                                           optimizer=optimizer)

        score = 1.0 * score / iterator.n_examples
        score_0r=1.0*score_0r/(iterator.n_examples)
        score_top10 = 1.0 * score_top10 / iterator.n_examples
        score_top9 = 1.0 * score_top9 / iterator.n_examples
        score_top8 = 1.0 * score_top8 / iterator.n_examples
        score_top7 = 1.0 * score_top7 / iterator.n_examples
        score_top6 = 1.0 * score_top6 / iterator.n_examples
        score_top5 = 1.0 * score_top5 / iterator.n_examples
        score_top4 = 1.0 * score_top4 / iterator.n_examples
        score_top3 = 1.0 * score_top3 / iterator.n_examples
        score_top2 = 1.0 * score_top2 / iterator.n_examples
        score_top1 = 1.0 * score_top1 / iterator.n_examples

        logger = logging.getLogger()
        logger.info("score_0r : {}".format(score_0r))
        logger.info("div_rate_every_turn : {}".format(1.0*div_rate_every_turn/iterator.n_examples))
        logger.info("score_top1~10 : {}".format([score_top1,score_top2,score_top3,score_top4,\
                                                score_top5,score_top6,score_top7,score_top8,\
                                                    score_top9,score_top10]))
        logger.info("score_reward_every_turn : {}".format(1.0*score_reward_every_turn/iterator.n_examples))

        return score

    def get_storage(self):
        return self.storage

    def apply_policy_gradient(self, sess, cum_rewards, padded_dialogue, seq_length, game_data, optimizer):

        # Compute cumulative reward TODO: move into an external function
        # cum_rewards = np.zeros_like(padded_dialogue, dtype=np.float32)
        # for i, (end_of_dialogue, r) in enumerate(zip(seq_length, final_reward)):
        #     cum_rewards[i, :(end_of_dialogue - 1)] = r  # gamma = 1

        # Create answer mask to ignore the reward for yes/no tokens
        answer_mask = np.ones_like(padded_dialogue)  # quick and dirty mask -> TODO to improve
        answer_mask[padded_dialogue == self.tokenizer.yes_token] = 0
        answer_mask[padded_dialogue == self.tokenizer.no_token] = 0
        answer_mask[padded_dialogue == self.tokenizer.non_applicable_token] = 0

        # Create padding mask to ignore the reward after <stop_dialogue>
        padding_mask = np.ones_like(padded_dialogue)
        padding_mask[padded_dialogue == self.tokenizer.padding_token] = 0
        # for i in range(np.max(seq_length)): print(cum_rewards[0][i], answer_mask[0][i],self.tokenizer.decode([padded_dialogue[0][i]]))

        # Step 4.4: optim step
        qgen = self.qgen.qgen  # retrieve qgen from wrapper (dirty)

        sess.run(optimizer,
                 feed_dict={
                     qgen.images: game_data["images"],
                     qgen.dialogues: padded_dialogue,
                     qgen.seq_length: seq_length,
                     qgen.padding_mask: padding_mask,
                     qgen.answer_mask: answer_mask,
                     qgen.cum_rewards: cum_rewards,
                 })
