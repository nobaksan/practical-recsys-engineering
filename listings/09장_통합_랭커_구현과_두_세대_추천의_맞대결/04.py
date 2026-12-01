# 전지면/recsys_mvp/data.py
def set_action_vocab(names):
    ACTIONS.clear(); ACTIONS.extend(names)
    ACTION_IDX.clear(); ACTION_IDX.update({a: i for i, a in enumerate(ACTIONS)})
