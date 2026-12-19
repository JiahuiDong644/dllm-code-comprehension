import unittest
from recalculate_efficiency import ar_cost, forward_cost, stable_fixed_schedule


class CostTests(unittest.TestCase):
    def setUp(self):
        self.p=dict(H=4,I=6,layers=2,kv_heads=1,head_dim=2,vocab=10)

    def test_kernel(self):
        # a=480, b=32, logits coefficient=80; q=3, kv=5
        self.assertEqual(forward_cost(self.p,3,5),2160)
        self.assertEqual(forward_cost(self.p,3,5,1),2000)

    def test_first_generated_token_is_prefill(self):
        self.assertEqual(ar_cost(self.p,3,1,True),1968)
        self.assertEqual(ar_cost(self.p,3,1,False),1968)

    def test_cached_and_uncached_second_token(self):
        self.assertEqual(ar_cost(self.p,3,2,True),1968+688)
        self.assertEqual(ar_cost(self.p,3,2,False),1968+2752)

    def test_stable_zero_transfer_steps_skipped(self):
        # 4 generated tokens, block=2; >=2 iterations per block yields the
        # same fixed-transfer count because zero-transfer passes are skipped.
        self.assertEqual(stable_fixed_schedule(self.p,4,4,4,2),
                         stable_fixed_schedule(self.p,4,4,8,2))

    def test_invalid_schedules(self):
        with self.assertRaises(ValueError): ar_cost(self.p,3,0,True)
        with self.assertRaises(ValueError): stable_fixed_schedule(self.p,4,8,1,2)

    def test_early_output_uses_original_steps_per_block(self):
        # Canvas 4, S=4: two denoising forwards plus one cache commit in block 1.
        expected=forward_cost(self.p,4,4)+3*forward_cost(self.p,2,6)
        self.assertEqual(stable_fixed_schedule(self.p,4,4,4,2,2,True),expected)
        self.assertEqual(stable_fixed_schedule(self.p,4,4,4,2,2,False),
                         expected-forward_cost(self.p,2,6))
        with self.assertRaises(ValueError): stable_fixed_schedule(self.p,4,4,4,2,1)


if __name__ == '__main__': unittest.main()
