"""Independent saved-result audit of grouped refit, NumPy only, no producer imports.

Closed-form models are reconstructed by augmented least squares, inner validation by
explicit grouped folds, and summaries by explicit source/repeat/class loops.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np

RECIPES = ['raw_fixed', 'dedup_fixed', 'dedup_nested']
ARMS = ['simple', 'probe', 'shuffle']
MODES = ['same', 'cross']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Checks:
    def __init__(self):
        self.counts = Counter()
        self.maximum_errors = {}
    def yes(self, value, name, context=''):
        if not value:
            raise AssertionError((name, context))
        self.counts[name] += 1
    def close(self, actual, expected, name, tolerance=1e-10, context=''):
        a, b = np.asarray(actual, float), np.asarray(expected, float)
        self.yes(a.shape == b.shape, 'shape_'+name, context)
        self.yes(np.isfinite(a).all() and np.isfinite(b).all(), 'finite_'+name, context)
        error = float(np.max(np.abs(a-b))) if a.size else 0.
        self.maximum_errors[name] = max(error, self.maximum_errors.get(name, 0.))
        self.yes(error <= tolerance, name, (context, error, tolerance))


def assigned_folds(names, salt, seed, number):
    def order(name):
        return hashlib.sha256((salt+'|'+str(seed)+'|'+name).encode()).digest()
    return {name: i % number for i, name in enumerate(sorted(names, key=order))}


def matrix_for(records, operator, recipe, arm, p):
    rows, targets, groups = [], [], []
    for record in records:
        image = record['image']
        displacement = 1 + int.from_bytes(hashlib.sha256((p['shuffle_salt']+'|shuffle|'+image).encode()).digest()[:4], 'big') % 3
        for a in range(4):
            anchor = record['anchors'][a]
            for s, strength in enumerate(p['strengths']):
                edit = anchor['measures'][4+operator*2+s]
                controls = list(anchor['controls']) + [v['energy'] for v in anchor['measures'][:4]]
                controls += [strength, edit['energy'], edit['changed_fraction'], edit['clipped_fraction']]
                if recipe != 'raw_fixed':
                    controls = [v for i, v in enumerate(controls) if i not in p['drop_control_indices']]
                if arm != 'simple':
                    probe_anchor = a if arm == 'probe' else (a+displacement) % 4
                    controls += [v['delta'] for v in record['anchors'][probe_anchor]['measures'][:4]]
                rows.append(controls)
                targets.append(edit['delta'])
                groups.append(image)
    return np.asarray(rows, float), np.asarray(targets, float), np.asarray(groups)


def reconstruct_ridge(x, y, z, penalty):
    # MSE mean + lambda*L2, intercept excluded from penalty.
    mean = np.sum(x, axis=0)/len(x)
    deviation = np.sqrt(np.sum((x-mean)**2, axis=0)/len(x))
    deviation[deviation < 1e-12] = 1.
    standardized = (x-mean)/deviation
    unpenalized_intercept_design = np.column_stack([np.ones(len(x)), standardized])
    regularizer = np.column_stack([np.zeros(x.shape[1]), np.sqrt(penalty)*np.eye(x.shape[1])])
    expanded = np.vstack([unpenalized_intercept_design/np.sqrt(len(x)), regularizer])
    response = np.r_[y/np.sqrt(len(x)), np.zeros(x.shape[1])]
    coefficient = np.linalg.lstsq(expanded, response, rcond=None)[0]
    state = dict(mean=mean, std=deviation, coefficient=coefficient[1:], intercept=coefficient[0])
    prediction = coefficient[0] + ((z-mean)/deviation) @ coefficient[1:]
    return prediction, state


def compare_tree(actual, expected, check, prefix='summary'):
    if isinstance(expected, dict):
        for key, value in expected.items():
            check.yes(key in actual, 'summary_key', prefix+'.'+key)
            compare_tree(actual[key], value, check, prefix+'.'+key)
    elif isinstance(expected, (list, tuple)):
        check.yes(len(actual) == len(expected), 'summary_length', prefix)
        for i, value in enumerate(expected):
            compare_tree(actual[i], value, check, prefix+'.'+str(i))
    elif isinstance(expected, (str, int)):
        check.yes(actual == expected, 'summary_discrete', prefix)
    else:
        check.close(actual, expected, 'summary_value', tolerance=1e-11, context=prefix)


def rebuild_summary(prediction, target, p):
    C, R, F, Q, A, M, N, T = prediction.shape
    recipes = {}
    source_losses = np.empty((C,R,Q,A,M,N))
    for c in range(C):
        for r in range(R):
            for q in range(Q):
                for a in range(A):
                    for mode in range(M):
                        for source in range(N):
                            # Average 16 ABSOLUTE ERRORS; never average predictions.
                            errors = [abs(float(prediction[c,r,f,q,a,mode,source,t])-float(target[c,f if mode==0 else 1-f,source,t]))
                                      for f in range(F) for t in range(T)]
                            source_losses[c,r,q,a,mode,source] = sum(errors)/len(errors)
    for q, recipe in enumerate(RECIPES):
        recipes[recipe] = {}
        for mo, mode in enumerate(MODES):
            # Explicit C,R,A mean over source; repeated splits remain paired.
            maes = [[[float(sum(source_losses[c,r,q,a,mo])/N) for a in range(A)] for r in range(R)] for c in range(C)]
            per_class = {}
            repeat_relative = []
            for r in range(R):
                rel = []
                for c in range(C):
                    simple, probe, shuffled = maes[c][r]
                    if min(simple, shuffled) <= 1e-12:
                        raise AssertionError('Degenerate denominator')
                    rel.append((simple-probe)/simple)
                repeat_relative.append(sum(rel)/C)
            for c, cls in enumerate(p['classes']):
                class_mae = [sum(maes[c][r][a] for r in range(R))/R for a in range(A)]
                class_repeat = [(maes[c][r][0]-maes[c][r][1])/maes[c][r][0] for r in range(R)]
                wins = sum(sum(source_losses[c,r,q,0,mo,n] for r in range(R))/R >
                           sum(source_losses[c,r,q,1,mo,n] for r in range(R))/R for n in range(N))
                per_class[cls] = dict(mae=dict(zip(ARMS,class_mae)), relative_improvement=(class_mae[0]-class_mae[1])/class_mae[0],
                    repeat_relative=class_repeat,positive_repeats=sum(v>1e-10 for v in class_repeat),source_wins=int(wins),source_count=N,
                    shuffle_relative=(class_mae[2]-class_mae[1])/class_mae[2])
            recipes[recipe][mode] = dict(macro_relative_improvement=sum(v['relative_improvement'] for v in per_class.values())/C,
                repeat_macro_relative=repeat_relative,positive_repeats=sum(v>1e-10 for v in repeat_relative),
                macro_shuffle_relative=sum(v['shuffle_relative'] for v in per_class.values())/C,class_results=per_class)
    main = recipes['dedup_nested']['same']
    local = [cls for cls in p['classes'] if main['class_results'][cls]['relative_improvement']>1e-10 and main['class_results'][cls]['positive_repeats']>=2]
    if main['macro_relative_improvement']>1e-10 and main['positive_repeats']>=2:
        flag='EXPLORATORY_SIGNAL_FOR_CONFIRMATION'
    elif local:
        flag='CLASS_SPECIFIC_EXPLORATORY_SIGNAL'
    else:
        flag='NO_CONSISTENT_EXPLORATORY_SIGNAL'
    return dict(recipes=recipes,exploration_flag=flag,local_signal_classes=local,
                evidence_status='DEVELOPMENT_REANALYSIS_NOT_INDEPENDENT_CONFIRMATION',replacement='NOT_ASSESSED'),source_losses


def execute_audit(args, check):
    stage = args.repo/'research/outputs/probe_refit_v1'
    p, seal = read(stage/'protocol.json'), read(stage/'freeze.json')
    inputs, splits = read(args.run/'inputs.json'), read(args.run/'splits.json')
    receipt, results = read(args.run/'receipt.json'), read(args.run/'results.json')
    check.yes(receipt['status']=='CPU_COMPLETE', 'producer_complete')
    check.yes(receipt['encoder_forwards']==0 and p['encoder_forward_cap']==0,'zero_encoder')
    check.yes(receipt['ridge_fits']==4320 and p['ridge_fit_cap']==4320,'fit_budget')
    check.yes(receipt['predictions']==82944,'prediction_budget')
    check.yes(receipt['seconds']<=p['wall_seconds'],'reported_wall_budget')
    check.yes(receipt['freeze_sha256']==sha(stage/'freeze.json'),'receipt_freeze_identity')
    for rel,digest in seal['sources'].items():
        check.yes(sha(args.repo/rel)==digest,'frozen_source_identity',rel)
    for rel,digest in seal['prepared'].items():
        check.yes(sha(args.run/rel)==digest,'frozen_prepared_identity',rel)
    for rel,digest in inputs['hashes'].items():
        check.yes(sha(args.input/rel)==digest,'old_input_identity',rel)
    for rel,digest in receipt['outputs_sha256'].items():
        check.yes(sha(args.run/rel)==digest,'output_identity',rel)
    check.yes(len(inputs['hashes'])==97,'input_file_count')
    check.yes(sha(args.input/'manifest.json')==p['original_manifest_sha256'],'original_manifest_identity')
    manifest = read(args.input/'manifest.json')
    records = {c: [] for c in p['classes']}
    for item in manifest['samples']:
        image=item['image']; rel='inference/'+hashlib.sha256(image.encode()).hexdigest()[:20]+'.json'
        record=read(args.input/rel)
        check.yes(record['image']==image and record['class_name']==item['class_name'] and record['complete'], 'record_identity_support', image)
        records[item['class_name']].append(record)
    arrays={}
    for cls in p['classes']:
        records[cls].sort(key=lambda r:r['image']);names=[r['image'] for r in records[cls]]
        check.yes(len(names)==24 and len(set(names))==24,'class_sources',cls)
        check.yes(names==inputs['images'][cls],'source_axis_order',cls)
        for operator in range(2):
            for recipe in RECIPES:
                for arm in ARMS:
                    mat=matrix_for(records[cls],operator,recipe,arm,p)
                    check.yes(np.isfinite(mat[0]).all() and np.isfinite(mat[1]).all(),'finite_rebuilt_design',(cls,operator,recipe,arm))
                    arrays[cls,operator,recipe,arm]=mat
            raw=arrays[cls,operator,'raw_fixed','simple'][0]
            check.yes(np.max(np.abs(raw[:,26]))==0,'dedup_convex_clipping',cls)
            check.yes(np.ptp(raw[:,3]+raw[:,5])<1e-6,'dedup_image_margin',cls)
            check.yes(np.ptp(raw[:,4]+raw[:,1])<1e-6,'dedup_local_margin',cls)
            check.yes(np.max(np.abs(raw[:,6]-raw[:,10:13].mean(axis=1)))<1e-12,'dedup_gray_linear',cls)
        for seed in p['seeds']:
            outer=assigned_folds(names,p['outer_salt'],seed,4)
            check.yes(splits[cls][str(seed)]['outer']==outer,'outer_hash_assignment',(cls,seed))
            check.yes(Counter(outer.values())=={i:6 for i in range(4)},'outer_source_counts',(cls,seed))
            for fold in range(4):
                train=[n for n in names if outer[n]!=fold]
                inner=assigned_folds(train,p['inner_salt']+'|'+cls+'|'+str(fold),seed,3)
                check.yes(splits[cls][str(seed)]['inner'][str(fold)]==inner,'inner_hash_assignment',(cls,seed,fold))
                check.yes(Counter(inner.values())=={i:6 for i in range(3)},'inner_source_counts',(cls,seed,fold))
                check.yes(set(inner).isdisjoint(n for n in names if outer[n]==fold),'inner_outer_source_isolation',(cls,seed,fold))
    fits=read(args.run/'fits.json')
    check.yes(len(fits)==864,'outer_model_count')
    model_keys=[(f['class_name'],f['seed'],f['fold'],f['train_operator'],f['recipe'],f['arm']) for f in fits]
    check.yes(len(set(model_keys))==864,'unique_outer_model_keys')
    with np.load(args.run/'predictions.npz',allow_pickle=False) as z:
        predictions,targets=z['predictions'],z['targets']
    check.yes(predictions.shape==(4,3,2,3,3,2,24,8),'prediction_axes')
    check.yes(targets.shape==(4,2,24,8),'target_axes')
    check.yes(np.isfinite(predictions).all() and np.isfinite(targets).all(),'finite_saved_predictions')
    for ci,cls in enumerate(p['classes']):
        for family in range(2):
            check.close(targets[ci,family].ravel(),arrays[cls,family,'raw_fixed','simple'][1],'saved_target_identity',0.)
    visited=np.zeros_like(predictions,dtype=np.uint8);audit_refits=0;inner_refits=0;penalties=Counter()
    for fit in fits:
        cls,seed,fold=fit['class_name'],fit['seed'],fit['fold']
        family=['shift','flip'].index(fit['train_operator']);recipe,arm=fit['recipe'],fit['arm']
        ci,ri=p['classes'].index(cls),p['seeds'].index(seed);qi,ai=RECIPES.index(recipe),ARMS.index(arm)
        names=inputs['images'][cls];split=splits[cls][str(seed)];outer=split['outer'];inner=split['inner'][str(fold)]
        train_names=[n for n in names if outer[n]!=fold];evaluate_names=[n for n in names if outer[n]==fold]
        check.yes(fit['fit_sources']==train_names and fit['evaluation_sources']==evaluate_names,'model_source_isolation',model_keys[audit_refits])
        x,y,groups=arrays[cls,family,recipe,arm];cross=arrays[cls,1-family,recipe,arm][0]
        train=np.array([g in set(train_names) for g in groups]);ev=~train
        check.yes(train.sum()==144 and ev.sum()==48,'outer_row_counts')
        chosen=p['fixed_lambda']
        if recipe=='dedup_nested':
            scores=[]
            for penalty in p['lambda_grid']:
                image_losses={}
                for validation_fold in range(3):
                    t=np.array([g in inner and inner.get(g)!=validation_fold for g in groups])
                    v=np.array([g in inner and inner.get(g)==validation_fold for g in groups])
                    check.yes(t.sum()==96 and v.sum()==48 and set(groups[t]).isdisjoint(groups[v]),'inner_row_isolation')
                    yh,_=reconstruct_ridge(x[t],y[t],x[v],penalty);inner_refits+=1
                    for name in sorted(set(groups[v])):
                        values=np.abs(yh[groups[v]==name]-y[v][groups[v]==name])
                        image_losses[name]=float(sum(values)/len(values))
                check.yes(set(image_losses)==set(train_names),'inner_validation_complete_sources')
                scores.append(sum(image_losses[n] for n in sorted(image_losses))/len(image_losses))
            check.close(fit['inner_mae'],scores,'inner_lambda_validation_MAE',1e-11)
            minimum=min(scores);chosen=max(lam for lam,value in zip(p['lambda_grid'],scores) if value<=minimum+1e-12)
        else:
            check.yes(fit['inner_mae'] is None,'fixed_no_inner_selection')
        check.yes(fit['penalty']==chosen,'selected_lambda_with_tie_rule',(cls,seed,fold,recipe,arm))
        penalties[recipe+'|'+arm+'|'+str(chosen)]+=1
        yh,state=reconstruct_ridge(x[train],y[train],np.vstack([x[ev],cross[ev]]),chosen);audit_refits+=1
        for field in ['mean','std','coefficient','intercept']:
            check.close(fit['model_state'][field],state[field],'outer_state_'+field,1e-10)
        source_indices=[i for i,n in enumerate(names) if n in set(evaluate_names)]
        for mode in range(2):
            observed=predictions[ci,ri,family,qi,ai,mode,source_indices,:].ravel()
            check.close(observed,yh[48*mode:48*(mode+1)],'outer_prediction_lstsq',1e-10)
            visited[ci,ri,family,qi,ai,mode,source_indices,:]+=1
    check.yes(audit_refits==864 and inner_refits==3456,'independent_reconstruction_count')
    check.yes((visited==1).all(),'each_scalar_prediction_once')
    rebuilt,source_losses=rebuild_summary(predictions,targets,p)
    compare_tree(results,rebuilt,check)
    # Explicit distinction: mean repeat ratios generally differs from ratio of averaged MAEs.
    primary=rebuilt['recipes']['dedup_nested']['same']
    return dict(status='PASS_INDEPENDENT_GROUPED_REFIT_AUDIT',producer_exploration_flag=rebuilt['exploration_flag'],
        primary_classmacro_relative=primary['macro_relative_improvement'],mean_of_repeat_relative=float(np.mean(primary['repeat_macro_relative'])),
        repeat_primary_relative=primary['repeat_macro_relative'],local_signal_classes=rebuilt['local_signal_classes'],
        independent_outer_reconstructions=audit_refits,independent_inner_reconstructions=inner_refits,
        scalar_predictions_checked=int(visited.size),lambda_selection_counts=dict(penalties),reconstructed_summary=rebuilt,
        distinct_source_image_IDs=96,independent_confirmation=False,new_encoder_forwards=0)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    files=[p for p in args.run.rglob('*') if p.is_file() and p.suffix in ['.json','.npz']]
    input_index=read(args.run/'inputs.json');files += [args.input/p for p in input_index['hashes']]
    before={str(p):sha(p) for p in files};check=Checks()
    result=dict(status='FAIL',review_type='INDEPENDENT_CPU_SAVED_RESULT_RECONSTRUCTION',new_encoder_forwards=0,
        limitations=['Independent ridge reconstructions are numerical verification, not new scientific candidates or independent experimental replications.',
                    'Original 96 sources are already exposed normal development data; acquisition/near-duplicate groups remain unknown.',
                    'Repeated OOF splits share sources; >=2/3 sign agreement is a descriptive exploration flag, not significance.',
                    'No images, original encoder, model weights or GT are loaded; this audit begins from previously verified compact measurements.',
                    'Same-operator and cross-operator results remain separate; losses, not predictions, are averaged across repeats.',
                    'No formal confidence interval or baseline replacement claim is made.'])
    try:result.update(execute_audit(args,check))
    except Exception as e:
        result['error']=repr(e);raise
    finally:
        unchanged={str(p):sha(p) for p in files}==before
        result.update(check_counts=dict(check.counts),maximum_errors=check.maximum_errors,inputs_unchanged=unchanged,inputs_sha256=before,
                      auditor_sha256=sha(__file__),numpy_version=np.__version__)
        if not unchanged:result['status']='FAIL_INPUT_CHANGED'
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:result[k] for k in ['status','producer_exploration_flag','primary_classmacro_relative','repeat_primary_relative','maximum_errors'] if k in result},indent=2))


if __name__=='__main__':main()
