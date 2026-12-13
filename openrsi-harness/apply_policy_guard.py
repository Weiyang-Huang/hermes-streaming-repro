"""Wire policy_guard into HERMES (run from the HERMES repo root). Idempotent; keeps a .prepatch backup."""
import shutil, os
p = "inference/qwenvl_hermes.py"
s = open(p).read()
if "policy_guard" in s:
    print("already patched"); raise SystemExit
shutil.copy(p, p + ".prepatch")
edits = [
    ("from inference.abstract_hermes import Abstract_Hermes\n",
     "from inference.abstract_hermes import Abstract_Hermes\nfrom inference import policy_guard\n"),
    ("""        current_k_states_len = self.kv_cache[0][0].shape[2]

        keep_indices_all_layers = self.prune_kv_cache_by_attention(
            attn_weights_local, attn_weights_global, attn_weights_mixed,
            num_keep=self.kv_size
        )
""",
     """        current_k_states_len = max(kv[0].shape[2] for kv in self.kv_cache)  # any layer over budget triggers compression

        keep_indices_all_layers = policy_guard.select(  # editable policy: inference/memory_policy.py
            self, attn_weights_local, attn_weights_global, attn_weights_mixed
        )
"""),
    ("        self._shrink_positions_and_rerotate_keys(keep_indices_all_layers)\n",
     "        policy_guard.verified_shrink(self, keep_indices_all_layers)\n"),
]
for a, b in edits:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(p, "w").write(s)
print("patched")
