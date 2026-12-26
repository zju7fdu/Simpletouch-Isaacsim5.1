"""CPU regression tests for F3 admission. No GPU or real collective is simulated as a pass."""

from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import hardware as hw


class FourCards(unittest.TestCase):
    def setUp(self):
        count = patch.object(hw, "WORLD", 4)
        count.start()
        self.addCleanup(count.stop)
        self.cards = [
            SimpleNamespace(name="NVIDIA H20", major=9, minor=0, total_memory=96 * hw.GIB)
            for _ in range(4)
        ]
        cuda = patch.object(hw.torch, "cuda")
        nccl = patch.object(hw.dist, "is_nccl_available", return_value=True)
        self.cuda = cuda.start()
        self.nccl = nccl.start()
        self.addCleanup(cuda.stop)
        self.addCleanup(nccl.stop)
        self.cuda.device_count.return_value = 4
        self.cuda.get_device_properties.side_effect = self.cards.__getitem__
        self.cuda.is_bf16_supported.return_value = True
        self.cuda.mem_get_info.side_effect = lambda i: (70 * hw.GIB, self.cards[i].total_memory)

    def test_h20_launcher_and_workers(self):
        cards = hw.check_hardware()
        self.assertEqual([c["index"] for c in cards], list(range(4)))
        self.assertEqual(self.cuda.set_device.call_args_list, [call(i) for i in range(4)])
        self.assertEqual(
            self.cuda.is_bf16_supported.call_args_list, [call(including_emulation=False)] * 4
        )
        for rank in range(4):
            self.cuda.reset_mock()
            self.assertEqual(hw.check_hardware(rank), [cards[rank]])
            self.cuda.set_device.assert_called_once_with(rank)
            self.cuda.mem_get_info.assert_called_once_with(rank)

    def test_eight_visible_gpus(self):
        self.cards.extend(self.cards[:])
        self.cuda.device_count.return_value = 8
        with patch.object(hw, "WORLD", 8):
            cards = hw.check_hardware()
            for rank in range(8):
                self.assertEqual(hw.check_hardware(rank), [cards[rank]])
            self.cuda.device_count.return_value = 16
            with self.assertRaisesRegex(RuntimeError, "exactly 8"):
                hw.check_hardware()

    def test_product_variants(self):
        for name, gb in (
            ("NVIDIA H20 96GB HBM3", 96),
            ("NVIDIA H100 80GB HBM3", 80),
            ("NVIDIA H100 PCIe", 80),
        ):
            with self.subTest(name=name):
                for p in self.cards:
                    p.name, p.total_memory = name, gb * hw.GIB
                self.assertEqual(hw.check_hardware(2)[0]["name"], name)
                self.assertEqual(len(hw.check_hardware()), 4)

    def test_reject_unrelated_models_and_partitions(self):
        for name in (
            "NVIDIA H200",
            "NVIDIA GH200",
            "NVIDIA H20X",
            "NVIDIA H20 MIG 7g.96gb",
            "NVIDIA A100",
        ):
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "full H20 or H100"):
                for p in self.cards:
                    p.name = name
                hw.check_hardware()

    def test_mixed_devices(self):
        self.cards[3].name = "NVIDIA H100 80GB HBM3"
        with self.assertRaisesRegex(RuntimeError, "same model"):
            hw.check_hardware(0)

    def test_count_and_rank(self):
        with self.assertRaisesRegex(RuntimeError, "LOCAL_RANK"):
            hw.check_hardware(4)
        for n in (0, 1, 2, 3, 8):
            self.cuda.device_count.return_value = n
            with self.assertRaisesRegex(RuntimeError, "exactly 4"):
                hw.check_hardware()

    def test_capabilities(self):
        self.nccl.return_value = False
        with self.assertRaisesRegex(RuntimeError, "NCCL"):
            hw.check_hardware()
        self.nccl.return_value = True
        self.cards[2].major = 8
        with self.assertRaisesRegex(RuntimeError, "GPU 2 .*SM"):
            hw.check_hardware()
        self.cards[2].major = 9
        self.cuda.is_bf16_supported.return_value = False
        with self.assertRaisesRegex(RuntimeError, "native BF16"):
            hw.check_hardware(2)

    def test_memory_boundaries(self):
        self.cards[2].total_memory = 75 * hw.GIB - 1
        with self.assertRaisesRegex(RuntimeError, "GPU 2 .*75 GiB"):
            hw.check_hardware()
        self.cards[2].total_memory = 75 * hw.GIB
        self.cuda.mem_get_info.side_effect = lambda i: (
            40 * hw.GIB + int(i != 2),
            self.cards[i].total_memory,
        )
        with self.assertRaisesRegex(RuntimeError, "GPU 2 .*40 GiB"):
            hw.check_hardware()
        self.assertEqual(hw.check_hardware(1)[0]["free_bytes"], 40 * hw.GIB + 1)


if __name__ == "__main__":
    unittest.main()
