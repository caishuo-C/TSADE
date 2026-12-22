from tqdm import tqdm
import numpy as np
import math
import sys
import logging

class BasicLooper(object):
    def __init__(self, config, oracle_wrapper, qgen_wrapper, guesser_wrapper, tokenizer, batch_size):

        self.tokenizer = tokenizer
        self.batch_size = batch_size

        self.max_no_question = 1
        print('*****************************')
        print('self.max_no_question:{}'.format(self.max_no_question))
        print('*****************************')
        self.oracle = oracle_wrapper
        self.guesser = guesser_wrapper
        self.qgen = qgen_wrapper

    def process(self, sess, iterator, mode, save_path=None, name=None, optimizer=None, store_games=False):

        # initialize the wrapper
        self.qgen.initialize(sess)
        self.oracle.initialize(sess)
        self.guesser.initialize(sess)

        games = []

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
        
        count_game=0
        count_turn=0
        count_repeated_game=0
        count_repeated_turn=0

        #统计每一轮真正0r的question占比
        div_rate_every_turn=np.zeros(self.max_no_question)
        score_reward_every_turn=np.zeros(self.max_no_question)

        score, total_elem = 0, 0
        for game_data in tqdm(iterator):

            ongoing_games = game_data["raw"]
            att_dict = {}
            beta_dict = {}

            bs=len(ongoing_games)
            

            #记录二分情况
            n_obj_list=[]
            targets_index=[]
            for b,game in enumerate(ongoing_games):
                n_obj_list.append(len(game.objects))
                #计算所有tgt_idx
                for i,obj in enumerate(game.objects):
                    if obj.id==game.object.id and obj.bbox==game.object.bbox:
                        targets_index.append(i)
            
            assert len(n_obj_list)==bs, 'len(n_obj_list)!=bs,{},{}'.format(len(n_obj_list),bs)

            last_turn_candidate_obj=[np.arange(n_obj_list[b]) for b in range(bs)]
            # cum_rewards_all_turn = [np.array([1]) for _ in range(self.batch_size)]
            
            # reward-二分-对话level
            reward_dialogue=[[] for _ in range(bs)]
            cum_reward_dialogue=np.zeros(bs)
            reward_dialogue_orig=[[] for _ in range(bs)]
            cum_reward_dialogue_orig=np.zeros(bs)

            #记录candidate范围缩小情况
            rewards_candidate_scope=[[] for _ in range(bs)]
            rewards_candidate_scope_final=np.zeros(bs)


            # Step 1: generate question/answer
            for no_question in range(self.max_no_question):

                # Step 1.1: Generate new question
                ongoing_games, att_dict= self.qgen.sample_next_question(sess, ongoing_games, att_dict, beta_dict, mode=mode)
                # ongoing_games, att_dict, beta_dict = self.qgen.sample_next_question(sess, ongoing_games, att_dict, beta_dict, mode=mode)

                # Step 1.2: Answer the question
                ongoing_games,answers_index_allobj = self.oracle.answer_question(sess, ongoing_games)

                
                for b in range(bs):
                    # if b==27:
                    #     print(1)

                    #计算当前轮candidate数量和目标数量
                    count_last_turn_candidate_obj=last_turn_candidate_obj[b].shape[0]
                    count_goal=max(1,math.ceil(count_last_turn_candidate_obj/2))
                    
                    #计算reward并累加
                    count = max(np.count_nonzero(answers_index_allobj[b][last_turn_candidate_obj[b]] == 0),\
                                np.count_nonzero(answers_index_allobj[b][last_turn_candidate_obj[b]] == 1))
                    score_reward=1-abs(count-count_goal)/count_goal
                    # rewards_now_turn[b]*=score_reward*(0.1*(1-no_question/self.max_no_question)+0.9*(count_goal/(n_obj/2)))
                    # rewards_now_turn[b]*=score_reward*(1)
                    # cum_rewards_all_turn[b] = np.concatenate((cum_rewards_all_turn[b], rewards_now_turn[b], [0]))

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
                    find_same_ans_tgt=answers_index_allobj[b]==answers_index_allobj[b][targets_index[b]]
                    # if len(np.nonzero(find_same_ans_tgt)[0])==0:
                    #     print(2)
                    last_turn_candidate_obj[b]=np.intersect1d(np.nonzero(find_same_ans_tgt)[0], last_turn_candidate_obj[b])
                    if targets_index[b] not in last_turn_candidate_obj[b]:
                        print('在过滤candidate时出现漏掉target的情况')
                        print(game_data,b)
                        sys.exit()
                        

                    #计算candidate范围缩小情况的分数
                    reward_candidate_scope=1-(len(last_turn_candidate_obj[b])-1)/(n_obj_list[b]-1)
                    # if reward_candidate_scope>1:
                    #     print(reward_candidate_scope)
                    # if rewards_candidate_scope[b] and reward_candidate_scope<rewards_candidate_scope[b][-1]:
                    #     print(reward_candidate_scope,rewards_candidate_scope[b][-1])
                    rewards_candidate_scope[b].append(reward_candidate_scope)



                # Step 1.3 Check if all dialogues are finished
                if all([g.user_data["has_stop_token"] for g in ongoing_games]):
                    break
            
            
            #后处理reward
            for b in range(bs):
                # if full_dialogues[b]==[]:
                #     cum_rewards_all_turn[b]=[]
                # else: 
                #     cum_rewards_all_turn[b]=cum_rewards_all_turn[b][np.arange(full_dialogues[b].shape[0])]
                
                #只计算stop前的句子的reward
                turn_actual=len(ongoing_games[b].question_ids)
                
                assert turn_actual==self.max_no_question,'turn_actual!=self.max_no_question,{},{}'.format(turn_actual,self.max_no_question)

                if turn_actual!=0:
                    cum_reward_dialogue[b]+=np.mean(reward_dialogue[b][:turn_actual])
                    cum_reward_dialogue_orig[b]+=np.mean(reward_dialogue_orig[b][:turn_actual])

                    #只依据stop时的candidate范围分数
                    rewards_candidate_scope_final[b]=rewards_candidate_scope[b][turn_actual-1]
                
                ongoing_games[b].r_dialog=cum_reward_dialogue[b]
                ongoing_games[b].r_candidate=rewards_candidate_scope_final[b]


            # padded_cum_rewards_all_turn, _ = list_to_padded_tokens(cum_rewards_all_turn, self.tokenizer,dtype=np.float32)


            # Step 2 : Find the object
            ongoing_games,found_top5,found_top4,found_top3,found_top2,found_top1 = self.guesser.find_object(sess, ongoing_games)

            score_top5 += np.sum(found_top5)
            score_top4 += np.sum(found_top4)
            score_top3 += np.sum(found_top3)
            score_top2 += np.sum(found_top2)
            score_top1 += np.sum(found_top1)


            #计算score_0r的得分
            score_0r+=np.sum(cum_reward_dialogue_orig)


            # games.extend(ongoing_games)
            if store_games:
                count_g,count_t,count_repeated_g,count_repeated_t=dump_dataset(ongoing_games, att_dict,
                # dump_dataset(ongoing_games, att_dict, beta_dict,
                             save_path=save_path,
                             # tokenizer=looper.tokenizer,
                             name=name + "." + mode)

                count_game+=count_g
                count_turn+=count_t
                count_repeated_game+=count_repeated_g
                count_repeated_turn+=count_repeated_t

            # Step 3 : Apply gradient
            if optimizer is not None:
                self.qgen.policy_update(sess, ongoing_games, optimizer=optimizer)

            # Step 4 : Compute score
            score += sum([g.status == "success" for g in ongoing_games])

            # Free the memory used for optimization -> DO NOT REMOVE! cd bufferize in looper_batchifier
            # for game in ongoing_games:
            #     game.flush()

        score = 1.0 * score / iterator.n_examples

        score_0r=1.0*score_0r/(iterator.n_examples)
        score_top5 = 1.0 * score_top5 / iterator.n_examples
        score_top4 = 1.0 * score_top4 / iterator.n_examples
        score_top3 = 1.0 * score_top3 / iterator.n_examples
        score_top2 = 1.0 * score_top2 / iterator.n_examples
        score_top1 = 1.0 * score_top1 / iterator.n_examples

        logger = logging.getLogger()
        logger.info("score_0r : {}".format(score_0r))
        logger.info("div_rate_every_turn : {}".format(1.0*div_rate_every_turn/iterator.n_examples))
        logger.info("score_top1~5 : {}".format([score_top1,score_top2,score_top3,score_top4,\
                                                score_top5]))
        logger.info("score_reward_every_turn : {}".format(1.0*score_reward_every_turn/iterator.n_examples))
        
        if store_games:
            logger.info('total_turn:{}  |total_repeated_turn:{} |repeated_turn_ratio:{}'.format(count_turn,count_repeated_turn,count_repeated_turn/count_turn))
            logger.info('total_game:{}  |total_repeated_game:{} |repeated_game_ratio:{}'.format(count_game,count_repeated_game,count_repeated_game/count_game))

        
        return score, games


class BasicLooperC(object):
    def __init__(self, config, oracle_wrapper, qgen_wrapper, guesser_wrapper, tokenizer, batch_size):

        self.tokenizer = tokenizer
        self.batch_size = batch_size

        self.max_no_question = 1

        self.oracle = oracle_wrapper
        self.guesser = guesser_wrapper
        self.qgen = qgen_wrapper

    def process(self, sess, iterator, mode, save_path=None, name=None, optimizer=None, store_games=False):

        # initialize the wrapper
        self.qgen.initialize(sess)
        self.oracle.initialize(sess)
        self.guesser.initialize(sess)

        games = []

        score, total_elem = 0, 0
        for game_data in tqdm(iterator):

            ongoing_games = game_data["raw"]
            att_dict = {}
            beta_dict = {}
            dis_lists = []

            # Step 1: generate question/answer
            for no_question in range(self.max_no_question):

                # Step 1.1: Generate new question
                ongoing_games, att_dict = self.qgen.sample_next_question(sess, ongoing_games, att_dict, beta_dict,
                                                                         mode=mode)
                # ongoing_games, att_dict, beta_dict = self.qgen.sample_next_question(sess, ongoing_games, att_dict, beta_dict, mode=mode)

                # Step 1.2: Answer the question
                ongoing_games = self.oracle.answer_question(sess, ongoing_games)

                _, distributes = self.guesser.find_object(sess, ongoing_games)
                if no_question == 0:
                    dis_lists.append([[1.0/20]*20]*len(distributes))
                dis_lists.append(distributes)

                # Step 1.3 Check if all dialogues are finished
                if all([g.user_data["has_stop_token"] for g in ongoing_games]):
                    break

            # Step 2 : Find the object
            ongoing_games, _ = self.guesser.find_object(sess, ongoing_games)
            # games.extend(ongoing_games)
            if store_games:
                dump_dataset(ongoing_games, att_dict,
                             # dump_dataset(ongoing_games, att_dict, beta_dict,
                             save_path=save_path,
                             # tokenizer=looper.tokenizer,
                             name=name + "." + mode)

            # Step 3 : Apply gradient
            if optimizer is not None:
                self.qgen.policy_update(sess, ongoing_games, dis_lists, optimizer=optimizer)

            # Step 4 : Compute score
            score += sum([g.status == "success" for g in ongoing_games])

            # Free the memory used for optimization -> DO NOT REMOVE! cd bufferize in looper_batchifier
            # for game in ongoing_games:
            #     game.flush()

        score = 1.0 * score / iterator.n_examples

        return score, games


class BasicLooperCR(object):
    def __init__(self, config, oracle_wrapper, qgen_wrapper, guesser_wrapper, tokenizer, batch_size):

        self.tokenizer = tokenizer
        self.batch_size = batch_size

        self.max_no_question = config['loop']['max_question']

        self.oracle = oracle_wrapper
        self.guesser = guesser_wrapper
        self.qgen = qgen_wrapper

    def process(self, sess, iterator, mode, save_path=None, name=None, optimizer=None, store_games=False):

        # initialize the wrapper
        self.qgen.initialize(sess)
        self.oracle.initialize(sess)
        self.guesser.initialize(sess)

        games = []

        score, total_elem = 0, 0
        for game_data in tqdm(iterator):

            ongoing_games = game_data["raw"]
            att_dict = {}
            beta_dict = {}
            dis_lists = []
            q_flags = []

            # Step 1: generate question/answer
            for no_question in range(self.max_no_question):

                # Step 1.1: Generate new question
                ongoing_games, att_dict, q_flag = self.qgen.sample_next_question(sess, ongoing_games, att_dict,
                                                                                 beta_dict,
                                                                                 mode=mode)
                # ongoing_games, att_dict, beta_dict = self.qgen.sample_next_question(sess, ongoing_games, att_dict, beta_dict, mode=mode)
                q_flags.append(q_flag)
                # Step 1.2: Answer the question
                ongoing_games = self.oracle.answer_question(sess, ongoing_games)

                _, distributes = self.guesser.find_object(sess, ongoing_games)
                if no_question == 0:
                    dis_lists.append([[1.0 / 20] * 20] * len(distributes))
                dis_lists.append(distributes)

                # Step 1.3 Check if all dialogues are finished
                if all([g.user_data["has_stop_token"] for g in ongoing_games]):
                    break

            # Step 2 : Find the object
            ongoing_games, _ = self.guesser.find_object(sess, ongoing_games)
            # games.extend(ongoing_games)
            if store_games:
                dump_dataset(ongoing_games, att_dict,
                             # dump_dataset(ongoing_games, att_dict, beta_dict,
                             save_path=save_path,
                             # tokenizer=looper.tokenizer,
                             name=name + "." + mode)

            # Step 3 : Apply gradient
            if optimizer is not None:
                self.qgen.policy_update(sess, ongoing_games, dis_lists, q_flags, optimizer=optimizer)

            # Step 4 : Compute score
            score += sum([g.status == "success" for g in ongoing_games])

            # Free the memory used for optimization -> DO NOT REMOVE! cd bufferize in looper_batchifier
            # for game in ongoing_games:
            #     game.flush()

        score = 1.0 * score / iterator.n_examples

        return score, games


def dump_dataset(games, att_dict, save_path, name="model"):
# def dump_dataset(games, att_dict, beta_dict, save_path, name="model"):
    import gzip
    import os
    import json
    import logging
    logger = logging.getLogger()

    with open(os.path.join(save_path, 'guesswhat_att.' + name + '.json'), 'a', encoding='utf-8') as f:
        
        count_game=len(games)
        count_turn=0
        count_repeated_game=0
        count_repeated_turn=0
        
        for _, game in enumerate(games):

            sample = {}

            qas = []
            for id, question, answers in zip(game.question_ids, game.questions, game.answers):
                qas.append({"question": question,
                            "answer": answers,
                            "id": id,
                            "p": 0})
            
            #计算总轮数、重复game、重复turn
            count_turn+=len(qas)
            len_qas=len(qas)
            len_qas_unique=len(set([q['question'] for q in qas]))
            if len_qas_unique!=len_qas:
                count_repeated_game+=1
                count_repeated_turn+=len_qas-len_qas_unique


            sample["id"] = game.dialogue_id
            sample["qas"] = qas
            sample["image"] = {
                "id": game.image.id,
                "width": game.image.width,
                "height": game.image.height,
                "coco_url": game.image.url,
                "file_name": game.image.filename
            }

            sample["objects"] = [{"id": o.id,
                                  "category_id": o.category_id,
                                  "category": o.category,
                                  "area": o.area,
                                  "bbox": o.bbox.coco_bbox,
                                  "segment": o.segment,  # no segment to avoid making the file too big
                                  } for o in game.objects]

            sample["object_id"] = game.object.id
            sample["id_guess_object"] = game.id_guess_object
            sample["status"] = game.status
            sample["att"] = att_dict[game.dialogue_id]
            # sample["beta"] = beta_dict[game.dialogue_id]

            f.write(json.dumps(sample))
            f.write('\n')

        return count_game,count_turn,count_repeated_game,count_repeated_turn
        