import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle
from sklearn.metrics import confusion_matrix
from scipy.stats import mannwhitneyu
import random
from scipy.stats import rankdata

from src.shared.utils import flatten

def restore_results(path):
    all_samples_data  = []
    for i in range(10):
        data_path = os.path.join(path, f'fold_box_data_{i}.pkl')
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        all_samples_data += data
    return all_samples_data
    
def build_entropy_df(results_df):
    prediction_matrix = results_df['CV_Fold_Preds'].to_list()

    entropy_dict = get_entropies(prediction_matrix)

    samples_id_list = results_df['samples_ids'].to_list()
    entropy_dict['Sample_ID'] = samples_id_list

    pat_ids = [sample_id.split('_')[1] for sample_id in samples_id_list]
    entropy_dict['Pat_ID'] = pat_ids

    true_labels_list = results_df['True_Label'].to_list()
    entropy_dict['True_Label'] = true_labels_list

    thr_list = results_df['best_thr'].to_list()
    entropy_dict['Thr'] = thr_list

    entropy_df = pd.DataFrame(entropy_dict)
    entropy_df['Pred_Label'] = (entropy_df['Mean_Pred'] > entropy_df['Thr']).astype(int)

    in_interval = (entropy_df['Cred_Int_Low'] <= entropy_df['Thr']) & (
    entropy_df['Thr'] <= entropy_df['Cred_Int_High']
    )
    
    entropy_df['Certain'] = 1 - (in_interval).astype(int)

    return entropy_df

def get_entropies(prediction_matrix):
    prediction_matrix = [flatten(preds) for preds in prediction_matrix]
    mean_preds = np.mean(prediction_matrix, axis=1)
    tot_entropies = [shannon_entropy(p) for p in mean_preds]

    preds_entopries = [[shannon_entropy(p) for p in sample_preds] for sample_preds in prediction_matrix]
    alat_entropy =  [np.mean(sample_preds_entopries) for sample_preds_entopries in preds_entopries]

    mutual_info = [max(tot_entropy - alat, 0) for tot_entropy, alat in zip(tot_entropies, alat_entropy)]

    cred_int_low, cred_int_high = np.percentile(prediction_matrix, [5, 95], axis=1)

    entropy_dict = {
        'Mean_Pred': mean_preds,
        'Tot_Entropy': tot_entropies,
        'Preds_Entropy': preds_entopries,
        'Alat_Entropy': alat_entropy,
        'Mutual_Info': mutual_info,
        'Pred_Matrix': prediction_matrix,
        'Cred_Int_Low': cred_int_low,
        'Cred_Int_High': cred_int_high,
    }

    print('mean_preds', mean_preds)
    print('tot_entropies', tot_entropies)
    print('alat_entropy', alat_entropy)
    print('mutual_info', mutual_info)
    return entropy_dict

def shannon_entropy(p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -(p*np.log(p) + (1-p)*np.log(1-p))



def get_performance(entropy_df):
    sensitivity, specificity, balanced_accuracy = get_performance_metrics(entropy_df)
    certain_pred_df = entropy_df[entropy_df['Certain'] == 1] # if thr falls into the uncertainty interval

    pos_coverage = get_class_coverage(entropy_df, certain_pred_df, positive=True)
    neg_coverage = get_class_coverage(entropy_df, certain_pred_df, positive=False)
    print(f'Pos Coverage: {pos_coverage}')
    print(f'Neg Coverage: {neg_coverage}')
    
    return {    'Sensitivity': sensitivity,
    'Specificity': specificity,
    'Balanced_Accuracy': balanced_accuracy,
    'Pos_Coverage': pos_coverage,
    'Neg_Coverage': neg_coverage,}
    
def get_performance_metrics(entropy_df):

    pred_scores = entropy_df['Mean_Pred'].to_numpy()
    pred_labels = entropy_df['Pred_Label'].to_numpy()
    true_labels = entropy_df['True_Label'].to_numpy()
    
    tn, fp, fn, tp = confusion_matrix(true_labels, pred_labels, labels=[0, 1]).ravel()
    sensitivity = get_sensitivity(tp, fn)
    specificity = get_specificity(tn, fp)
    balanced_accuracy = get_balanced_accuracy(sensitivity, specificity)
    
    print(f'Sensitivity: {sensitivity}')
    print(f'Specificity: {specificity}')
    print(f'Balanced Accuracy: {balanced_accuracy}')
    return sensitivity, specificity, balanced_accuracy



def get_sensitivity(tp, fn):
    return tp / (tp + fn)

def get_specificity(tn, fp):
    return tn / (tn + fp)

def get_balanced_accuracy(sensitivity, specificity):
    return (sensitivity + specificity) / 2


def get_class_coverage(entropy_df, certain_pred_df, positive=True):
    target_class = 1 if positive else 0
    total_class_samples = (entropy_df['True_Label'] == target_class).sum()
    accepted_class_samples = (certain_pred_df['True_Label'] == target_class).sum()
    
    return accepted_class_samples / total_class_samples if total_class_samples > 0 else np.nan


def perform_mannwhitneyu_test(entropy_df, ref_class = 1):

    #if ref_class = 1 we are testing whether the negative class' mutual info is sistematically higher then the positive class
    null_mutual_info = entropy_df.loc[entropy_df['True_Label'] == ref_class, 'Mutual_Info']
    mutual_info = entropy_df.loc[entropy_df['True_Label'] == 1 - ref_class, 'Mutual_Info']

    u_stat, p_val = mannwhitneyu(mutual_info, null_mutual_info, alternative='greater')

    mutual_n, null_n = len(mutual_info), len(null_mutual_info)
    rank_biserial = (2 * u_stat) / (null_n * mutual_n) - 1 

    print(f"U_null: {u_stat:.1f}, p-value: {p_val:.4f}, rank-biserial r: {rank_biserial:.3f}")

    return {'u_stat': u_stat, 
            'p_val': p_val, 
            'rank_biserial':rank_biserial}




def get_permuted_clustered_ids(entropy_df, unique_pat_ids):
    chosen_idx_list = []
    for pat_id in unique_pat_ids:

        samples_idx = entropy_df[entropy_df['Pat_ID'] == pat_id].index
        #print(f'Pat_ID: {pat_id}, n_samples: {samples_idx}')
        idx = np.random.choice(samples_idx)
        #print('idx:', idx)
        chosen_idx_list.append(idx)
    return chosen_idx_list

def is_feasible(entropy_df):
        g = entropy_df.groupby('Pat_ID')['True_Label']
        n_groups_with_neg = (g.min() == 0).sum()   
        n_groups_with_pos = (g.max() == 1).sum()  
        if n_groups_with_neg < 2 or n_groups_with_pos < 2 or g.ngroups < 4:
            return False
        else:
            return True 
            
def get_clustered_theta_bs(entropy_df, iterations = 5000, seed = 42):

   # samples_ids = entropy_df['Sample_ID']
    pat_ids = entropy_df['Pat_ID']

    unique_pat_ids = np.unique(pat_ids)

    np.random.seed(seed)

    counter = 0
    tot_iterations = 0

    theta_obs_list = []
    theta_null_list = []


    feasible = is_feasible(entropy_df)
    if not feasible:
        return {'theta_feasible': False}
    
    while counter < iterations:
        tot_iterations += 1

        chosen_idx_list = get_permuted_clustered_ids(entropy_df, unique_pat_ids)
        
        perm_entropy_df = entropy_df[entropy_df.index.isin(chosen_idx_list)]
        ext_labels_list = perm_entropy_df['True_Label'].to_list()
        if ext_labels_list.count(0) < 2 or ext_labels_list.count(1) < 2:
                continue
            
        counter += 1

        #   THETA HAT OBS
        theta_hat = get_theta(perm_entropy_df)

        null_perm_entropy_df = get_null_perm_df(perm_entropy_df)
        null_theta_hat = get_theta(null_perm_entropy_df)


        theta_obs_list.append(theta_hat)
        theta_null_list.append(null_theta_hat)
        if tot_iterations > 100 * iterations:
            raise RuntimeError(
                f"Exceeded maximum attempts ({100 * iterations}) while sampling balanced patient clusters."
            )

    print('tot_iterations', tot_iterations)
    print('counter', counter)

    mean_theta_obs = np.mean(theta_obs_list)
    std_theta_obs = np.std(theta_obs_list)
    tot_higher = (np.array(theta_null_list) >= mean_theta_obs).sum()
    p_val_over_mean = tot_higher/len(theta_null_list)

    print(f'mean_theta_obs: {mean_theta_obs}')
    print(f'std_theta_obs: {std_theta_obs}')
    print(f'tot_higher: {tot_higher}')
    print('p_val over mean_theta_obs', p_val_over_mean)

    return {'theta_feasible': True,
            'theta_obs': mean_theta_obs,
            'theta_std': std_theta_obs,
            'p_val_over_mean': p_val_over_mean,
            'tot_iterations': tot_iterations,
            'counter': counter,
           }


def get_theta(perm_entropy_df, test_class=0):
    perm_entropy_df = perm_entropy_df.copy()
    perm_entropy_df['Mutual_Rank'] = rankdata(perm_entropy_df['Mutual_Info'])  

    test_df = perm_entropy_df[perm_entropy_df['True_Label'] == test_class]
    other_df = perm_entropy_df[perm_entropy_df['True_Label'] == 1 - test_class]

    test_wilkoxon_mann_score = wilkoxon_mann_score(test_df)
    theta_hat = test_wilkoxon_mann_score / (len(test_df) * len(other_df))
    return theta_hat

def wilkoxon_mann_score(group_df):
    R = group_df['Mutual_Rank'].sum()
    n = len(group_df)

    return R - n*(n+1)/2


def get_null_perm_df(perm_entropy_df):
    null_labels = perm_entropy_df['True_Label'].to_list()
    np.random.shuffle(null_labels)
    null_perm_entropy_df = perm_entropy_df.copy()
    null_perm_entropy_df['True_Label'] = null_labels
    return null_perm_entropy_df


def show_all_LOPO_prediction_intervals(entropy_df, ci_level=90, save_dir=None,
                                     file_name=None, title=None, fold_or_seed='Fold'):
    sns.set_style("ticks")
    df = entropy_df.reset_index(drop=True).copy()

    timepoints_labels = df['True_Label'].tolist()
    timepoints_trials_scores = df['Pred_Matrix'].tolist()
    sample_thr = df['Thr'].to_numpy()
    means = df['Mean_Pred'].to_numpy()
    lows = df['Cred_Int_Low'].to_numpy()
    highs = df['Cred_Int_High'].to_numpy()
    x_axis_1_labels = df['Sample_ID'].tolist()

    grouped_df = df.groupby('Pat_ID', sort=False)
    thresholds_list = grouped_df['Thr'].first().tolist()
    num_samples_cum = grouped_df.size().cumsum().tolist()

    if 'perc' in df.columns:
        timepoints_blast_perc = df['perc'].tolist()
        round_timepoints_blast_perc = [round(perc, 3) for perc in timepoints_blast_perc]
        has_perc = True
    else:
        has_perc = False

    
    is_uncertain = 1 - df['Certain'].to_numpy() 

    n_box = len(timepoints_labels)
    x_positions = np.arange(1, n_box + 1)
    fig, ax = plt.subplots(figsize=(max(0.5 * n_box, 4), 4))

    certain_label_added = False
    uncertain_label_added = False

    for s in range(n_box):
        x_pos = x_positions[s]
        if is_uncertain[s]:
            color_ci = '#DD8452'  # orange
            lbl = f'{ci_level}% CI (Abstain)' if not uncertain_label_added else None
            uncertain_label_added = True
            linewidth = 2
            alpha=0.85
        else:
            color_ci = 'black' # blue
            lbl = f'{ci_level}% CI (Certain)' if not certain_label_added else None
            certain_label_added = True
            linewidth = 1
            alpha=0.5
            
        ax.vlines(x=x_pos, ymin=lows[s], ymax=highs[s], color=color_ci, linewidth=linewidth, alpha=alpha, label=lbl, zorder=2)
        ax.hlines(y=[lows[s], highs[s]], xmin=x_pos - 0.18, xmax=x_pos + 0.18, color=color_ci, linewidth=linewidth, alpha=alpha, zorder=2)

    for s, sample in enumerate(timepoints_trials_scores):
        for p, point in enumerate(sample):
            label = f'i-th {fold_or_seed} Prediction' if s == 0 and p == 0 else None
            ax.scatter(s + 1, point, color='grey', alpha=0.6, label=label, s=10, zorder=3)

    # mean predictions in dashed red lines
    for s in range(n_box):
        mean_lbl = 'CV Mean Prediction' if s == 0 else None
        ax.hlines(y=means[s], xmin=x_positions[s] - 0.22, xmax=x_positions[s] + 0.22,
                  color='red', linestyles='--', linewidth=2, alpha=0.9, label=mean_lbl, zorder=4)

    ax.set_xlim(0.5, n_box + 0.5)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_axis_1_labels, rotation=45, ha='right', fontsize=7)
    ax.set_xlabel("True Samples Labels")
    ax.set_ylabel("Positivity Score")

    if has_perc:
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(ax.get_xticks())
        ax2.set_xticklabels(round_timepoints_blast_perc, fontsize=7)
        ax2.set_xlabel("% of Unhealthy cells per Sample")

    # thr in red (alpha 0.5) and dotted vertical lines to separate patients (and lopo folds in this case)
    for i, threshold in enumerate(thresholds_list):
        x_min = 0.5 if i == 0 else num_samples_cum[i - 1] + 0.5
        x_max = num_samples_cum[i] + 0.5
        box_label = 'j-th LOPO Threshold' if i == 0 else None

        ax.hlines(y=threshold, xmin=x_min, xmax=x_max, color='red',
                  linestyles='solid', label=box_label, linewidth=1.5, alpha=0.3)
        ax.vlines(x=x_max, ymin=-0.05, ymax=1.05, color='grey', linestyle='--', alpha=0.5)

    ax.hlines(y=0.5, xmin=0.5, xmax=num_samples_cum[-1] + 0.5, color='black',
              linestyles='dotted', label='Default Threshold = 0.5', linewidth=1.5, alpha=0.3)

    # misprediction marks 
    mis_cert_label = True
    mis_abst_label = True

    for s in range(n_box):
        thr = sample_thr[s]
        true_label = timepoints_labels[s]
        pred_label = 1 if means[s] > thr else 0

        if true_label != pred_label:
            if is_uncertain[s]:
                ax.scatter(s + 1, 1.025, color='red', marker='o', facecolors='none', s=40, linewidths=1.5, zorder=5,
                           label='Misclassified (Abstained / Saved)' if mis_abst_label else None)
                mis_abst_label = False
            else:
                ax.scatter(s + 1, 1.025, color='red', marker='x', s=40, linewidths=1.5, zorder=5,
                           label='Misclassified (Certain)' if mis_cert_label else None)
                mis_cert_label = False

    ax.set_ylim(-0.05, 1.06)
    if title is None:
        title = "Empirical Prediction Intervals (5th–95th percentiles) & Selective Prediction across LOPOCV Iterations"

    plt.title(title)
    ax.legend(fontsize=7, loc='lower left')

    if save_dir:
        if file_name is None:
            file_name = '5.2.all_empirical_intervals.pdf'
        fig.savefig(f'{save_dir}/{file_name}', format='pdf', bbox_inches='tight')

    plt.show()
    plt.close()


def show_stacked_bar_plot(sorted_entropy_df):
    sns.set_style("ticks")

    alat = np.array(sorted_entropy_df['Alat_Entropy'].to_list())
    mutual = np.array(sorted_entropy_df['Mutual_Info'].to_list())
    samples_id_list = sorted_entropy_df['Sample_ID'].to_list()
    true_labels = sorted_entropy_df['True_Label'].to_numpy()

    
    has_preds = 'Pred_Label' in sorted_entropy_df.columns
    if has_preds:
        misclassified = sorted_entropy_df['Pred_Label'].to_numpy() != true_labels

    x = np.arange(len(samples_id_list))
    fig, ax = plt.subplots(figsize=(max(0.5 * len(samples_id_list), 6), 4.2))

    
    ax.bar(x, alat, width=0.82, color='#4C72B0', edgecolor='white', linewidth=0.8,
          label='Aleatoric Uncertainty (Expected Entropy)')
    ax.bar(x, mutual, width=0.82, bottom=alat, color='#DD8452', edgecolor='white', linewidth=0.8,
          label='Epistemic Uncertainty (Mutual Information)')

    
    ax.set_xticks(x)
    ax.set_xticklabels(samples_id_list, rotation=45, ha='right', fontsize=8)
    for tick_label, y_true in zip(ax.get_xticklabels(), true_labels):
        if y_true == 0:
            tick_label.set_color('#C44E52')
            tick_label.set_fontweight('bold')

    if has_preds:
        tot = alat + mutual
        mis_x = x[misclassified]
        mis_y = tot[misclassified] + 0.02
        ax.scatter(mis_x, mis_y, color='red', marker='x', s=50, linewidths=1.5, zorder=5,
                  label='Misclassified')

    
    ax.plot([], [], ' ', label='Red X-labels = True MRD-')

    ax.set_ylabel("Entropy (nats)")
    ax.set_xlabel("Samples (sorted by Mutual Information)")
    ax.set_title("Uncertainty Decomposition: Aleatoric vs. Epistemic across LOPOCV Samples")
    ax.set_ylim(0, max(alat + mutual) * 1.12)
    ax.legend(fontsize=8, loc='upper left', frameon=True)

    plt.tight_layout()
    plt.show()


def entropy_study(results_df, seed = 42, ci_level = 90, iterations = 5000, plot = True):
    metrics_dict = {}

    entropy_df = build_entropy_df(results_df) 
    if plot:
        show_all_LOPO_prediction_intervals(entropy_df, ci_level=ci_level)
    
    sorted_entropy_df = entropy_df.sort_values('Mutual_Info')
    
    mutual_rank = list(range(1, len(sorted_entropy_df) + 1))
    
    if plot:
        show_stacked_bar_plot(sorted_entropy_df)
    
    
    # compute perfromance metrics
    performance_dict = get_performance(entropy_df)
    
    metrics_dict.update(performance_dict) # add metrics to the results dict
    
    mannwhitneyu_test_dict = perform_mannwhitneyu_test(entropy_df)
    metrics_dict.update(mannwhitneyu_test_dict)
    
    theta_bs_results_dict = get_clustered_theta_bs(entropy_df, iterations = iterations, seed = seed)
    metrics_dict.update(theta_bs_results_dict)
    return metrics_dict

