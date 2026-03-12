import dspy

train_examples = [
    dspy.Example(
        user_query="Your name is Omar Anderson and your zip code is 19031. You are logical, independent, relaxing, polite. Return #W6067464 via credit_card_4190576: Electric Kettle; Wall Clock; ",
        ground_truth_actions=[
            {
                "name": "return_delivered_order_items",
                "kwargs": {
                    "order_id": "#W6067464",
                    "item_ids": ["9624127908", "8917609800"],
                    "payment_method_id": "credit_card_4190576"
                }
            }
        ]
    ).with_inputs("user_query"),

    dspy.Example(
        user_query="Your name is Sophia Nguyen and your zip code is 20171. You are confident, organized. Return #W6619432 via paypal_3738584: Dumbbell Set; Yoga Mat; ",
        ground_truth_actions=[
            {
                "name": "return_delivered_order_items",
                "kwargs": {
                    "order_id": "#W6619432",
                    "item_ids": ["3735133539", "6195938807"],
                    "payment_method_id": "paypal_3738584"
                }
            }
        ]
    ).with_inputs("user_query"),

    dspy.Example(
        user_query="Your name is James Li and your email is james.li4495@example.com. You are rigid, confident, happy, curious, pessimistic. Return #W4435622 via gift_card_1725971: Water Bottle; ",
        ground_truth_actions=[
            {
                "name": "return_delivered_order_items",
                "kwargs": {
                    "order_id": "#W4435622",
                    "item_ids": ["6777246137"],
                    "payment_method_id": "gift_card_1725971"
                }
            }
        ]
    ).with_inputs("user_query"),
]
