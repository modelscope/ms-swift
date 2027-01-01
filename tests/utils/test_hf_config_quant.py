# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest

from swift.dev.utils.hf_config import HfConfigFactory as DevHfConfigFactory
from swift.utils import HfConfigFactory


class TestBnbQuantInfo(unittest.TestCase):

    def _check_factory(self, factory):
        # Older configs / converters only write the public `load_in_*` keys.
        for bits in (4, 8):
            config = {
                'quantization_config': {
                    'quant_method': 'bitsandbytes',
                    f'load_in_{bits}bit': True,
                    'bnb_4bit_compute_dtype': 'bfloat16',
                }
            }
            quant_info = factory.get_quant_info(config)
            self.assertEqual(quant_info['quant_method'], 'bnb')
            self.assertEqual(quant_info['quant_bits'], bits)

        # Newer transformers store `_load_in_*` as well.
        for bits in (4, 8):
            config = {'quantization_config': {'quant_method': 'bitsandbytes', f'_load_in_{bits}bit': True}}
            quant_info = factory.get_quant_info(config)
            self.assertEqual(quant_info['quant_bits'], bits)

        config = {
            'quantization_config': {
                'quant_method': 'bitsandbytes',
                'load_in_4bit': False,
                'load_in_8bit': False,
            }
        }
        quant_info = factory.get_quant_info(config)
        self.assertEqual(quant_info['quant_method'], 'bnb')
        self.assertNotIn('quant_bits', quant_info)

    def test_bnb_quant_bits_v4(self):
        self._check_factory(HfConfigFactory)

    def test_bnb_quant_bits_v5(self):
        self._check_factory(DevHfConfigFactory)


if __name__ == '__main__':
    unittest.main()
