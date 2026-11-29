"""Assemble the final metrics.json (summary first + all side experiments). usage: python3 finalize.py <dir with metrics.json>"""
import json, sys, os
outd = sys.argv[1]; C = os.path.expanduser('~/dz/title/cache/'); M = json.load(open(outd + '/metrics.json'))
lj = lambda f: json.load(open(C + f)) if os.path.exists(C + f) else None
pick = lambda m: {k: round(v, 4) for k, v in m['title_only'].items()}
S = {'validation_set': 'holdout queries 0..9999, scenario 0 = title only (1045 queries); metric = NDCG@50, Recall@50, harmonic mean (hm), plus recall@500',
     'exact_match_baseline': pick(M['exact_match_baseline']),
     'zero_shot_e5_base_title_knn': pick(M['zero_shot_encoder_fuzzy_only']),
     'finetuned_e5_base_title_knn': pick(M['finetuned_encoder_fuzzy_only']),
     'finetuned_title_knn_plus_exact_boost': pick(M['best_blend_finetuned_plus_exact']),
     'DELIVERABLE_finetuned_title_knn_plus_artist_name_match': pick(M['title_knn_plus_artist_name_match']),
     'mean_hm_scenarios_0_and_1_scored_title_only': {k: round(M[k]['mean_hm_s0_s1'], 4) for k in ['exact_match_baseline', 'zero_shot_encoder_fuzzy_only', 'finetuned_encoder_fuzzy_only', 'title_knn_plus_artist_name_match']},
     'note': 'hyper-parameters were tuned on the mean hm of validation scenarios 0 and 1 (both scored with the title only, ~1984 queries); differences below ~0.002 are within noise'}
X = {'ensemble_ft_plus_zeroshot_cos_and_length_norm (mean hm s0,s1)': lj('exp_res.json'),
     'title_to_playlist_retrieval_in_content_space_blend (mean hm s0,s1)': lj('plret_v2.json'),
     'two_stage_pseudo_seed_cf (mean hm s0,s1)': lj('two_best.json'),
     'artist_name_match_tuning (mean hm s0,s1)': lj('art_best.json'),
     'downstream_fuzzy_title_sim_inside_playlist_knn_cf (all scenarios, 3000 val queries)': lj('down_res.json')}
out = {'summary': S, 'deliverable_config': M.get('deliverable_config'), 'details': {k: v for k, v in M.items() if isinstance(v, dict) and 'title_only' in v}, 'side_experiments': X}
json.dump(out, open(outd + '/metrics.json', 'w'), indent=1); print(json.dumps(S, indent=1))
