import os
import time

import optuna
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import pickle
import time
import glob
import seaborn as sns

from src.shared.timepoints_elaboration import (donation_extraction, get_sample_ids,  
                                                donor_division, sort_dataset,
                                                get_patient_identifier, get_sorted_df)
from src.shared.labels import retrieve_labels

from src.sample_level.bayesian_tuning import BO_tuning
from src.sample_level.training import fit
from src.sample_level.testing import predict, trials_test_BinCellCNN
from src.sample_level.configs import (
    build_tuning_config, build_training_config, get_param_list_dict, build_default_config)
from src.sample_level.empirical_intervals import get_entropies

from src.shared.utils import save_element, load_element

from seed_manager import SeedManager
from memory_utils import clear_RAM

from src.shared.cv_folds import remove_test_patients_from_categories, classic_CV_train_val_splits


def load_new_data(config, data_folder_path, mem = None): #, remove_columns = None, label_column = 'IsBlast', sequence = 'sample_', labels_level = 'cell'):

    remove_columns = config['remove_columns']
    label_column = config['label_column']
    sequence = config['sequence']
    separator = config['separator']
    decimal = config['decimal']
    ext = config['extension']

    files_list = glob.glob(os.path.join(data_folder_path, ext))
    files_list = sorted(
        files_list,
        key=lambda f: tuple(
            float(x) for x in get_patient_identifier(f, sequence=sequence, ext=ext)
        )
    )
    print(files_list)
    ALL_DATASETS = []

    multiple_donations = {}
    samples_info_dict = {}
    counter = 0

    for file_path in files_list:

        patient_id, time_point_days = get_patient_identifier(file_path, sequence = sequence, ext = ext)

        str_patient_id = str(int(patient_id))
        if str_patient_id not in multiple_donations.keys():

                    multiple_donations[str_patient_id] = []
                    multiple_donations[str_patient_id].append(counter)
        else:
                    multiple_donations[str_patient_id].append(counter)


        sample = pd.read_csv(file_path, sep = separator, decimal = decimal).astype('float32')
        print(sample.head())
        if remove_columns:
            for col in remove_columns:
                if col in sample.columns:
                    print('col', col)
                    sample = sample.drop(columns=[col])
        print(sample.head())
        ALL_DATASETS.append(sample)

        samples_info_dict[counter] = [len(sample), patient_id, time_point_days, None]

        print(f"Elaborating file {counter}: {file_path}") # log
        counter += 1
    print('samples_info_dict', samples_info_dict)
    samples_info_df = get_sorted_df(samples_info_dict, labels_level = 'sample')

    sorted_patients = np.unique(samples_info_df['patient_id'])
    sorted_ALL_DATASETS, sorted_multiple_donations = sort_dataset(ALL_DATASETS, multiple_donations, sorted_patients)

    return sorted_ALL_DATASETS, samples_info_df


def generate_clinical_folds(config, multiple_donations, ALL_DATASETS = None, mem = None, seed_manager = None):
    """
    Builds the full LOPOCV structure: for each left-out patient, generates the inner
    k-fold CV splits for hyperparameter tuning.

    """
    folds = config['n_cv_folds']
    label_column = config['label_column']
    if mem:
        (ALL_DATASETS,) = mem.load_variables(['ALL_DATASETS'])

    if seed_manager is None:
            CV_seed = 42
    else:
            CV_seed = seed_manager.get_seed(f'Patient_division')
    print('CV_seed', CV_seed)
    healthy_donors, blast_donors, mixed_donors = donor_division(multiple_donations, ALL_DATASETS, label_column = label_column)

    # defined the External validation set, remove the patients from the categories
    h_pat, b_pat, m_pat, tot_pat = remove_test_patients_from_categories(healthy_donors, blast_donors, mixed_donors)

    # remove the Left Out patient and generate the folds for the 5 folds CV
    k_folds = classic_CV_train_val_splits(h_pat, b_pat, m_pat, tot_pat, folds = folds, shuffle_seed = CV_seed)

    clear_RAM(['ALL_DATASETS'])
    return k_folds
   


def tuning_and_train_model(BinCellCnn, config, experiment_path, train_kfolds, multiple_donations, ALL_DATASETS, ALL_DATASETS_LABELS, mem = None, seed_manager = None):
    
    # --- Seed parameters ---
    #starting_seed = config['starting_seed']

    #param_list_dict = get_param_list_dict(config)

    #print(param_list_dict)
    
    full_process_time_start = time.time()

    tuning_save_dir = f'{experiment_path}/tuning/'
    os.makedirs(tuning_save_dir, exist_ok=True)
    weights_outdir = f'{tuning_save_dir}/weights'
    os.makedirs(weights_outdir, exist_ok=True)

    ## === load the samples === ##
    tuning_config = build_tuning_config(config)
    print('tuning_config', tuning_config)

    if tuning_config['perform_tuning']:
        param_list_dict = get_param_list_dict(config)

        print(param_list_dict)

    #tuning_config = build_tuning_config(config)

        best_ncells, best_nsubs, best_bs, _ = BO_tuning(
                LOPOCV_fold_idx=0,
                train_kfolds=train_kfolds,
                param_list_dict=param_list_dict,
                BinCellCnn=BinCellCnn,
                multiple_donations=multiple_donations,
                ALL_DATASETS=ALL_DATASETS,
                ALL_DATASETS_LABELS = ALL_DATASETS_LABELS,
                outdir=weights_outdir,
                mem=mem,
                seed_manager=seed_manager,
                tuning_config = tuning_config,
                tuning_save_dir = tuning_save_dir
            )

        # save seeds and timing
        bayesian_LOPOCV_time = time.time() - full_process_time_start
        print(f'bayesian_LOPOCV_time: {bayesian_LOPOCV_time}')


        # === Training === #

        print(f'Theta*: {best_ncells, best_nsubs, best_bs}')
        training_config = build_training_config(config, best_ncells, best_nsubs, best_bs)


    else:
        training_config = build_default_config(config)
       

    training_save_dir = f'{experiment_path}/training/'
    os.makedirs(training_save_dir, exist_ok=True)

    weights_outdir = f'{training_save_dir}/weights'
    os.makedirs(weights_outdir, exist_ok=True)

    CV_models, best_thr = fit(multiple_donations = multiple_donations,
                                               ALL_DATASETS = ALL_DATASETS,
                                               ALL_DATASETS_LABELS = ALL_DATASETS_LABELS,
                                               BinCellCnn = BinCellCnn,
                                               config = training_config,
                                               mem = mem,
                                               seed_manager = seed_manager,
                                               save_dir = training_save_dir,
                                               outdir = weights_outdir,
                                               train_kfolds = train_kfolds)
    fold_end = time.time()
    print(f'\n Time elapsed process started: {fold_end - full_process_time_start}\n')

    seed_manager.save_state(experiment_path)

    return CV_models, best_thr



def clinical_predict(new_unlabelled_samples, training_save_dir, test_save_dir, seed_manager = None):
            # Predict and Classify test samples

            CV_models = load_element(training_save_dir, 'CV_models')
            test_samples_preds = []

            for models_list in CV_models:
                w_init_preds_per_sample_list, original_results_list = trials_test_BinCellCNN(models_list,
                                                                                             new_unlabelled_samples, 
                                                                                             mem = None, 
                                                                                             seed_manager = seed_manager)
                print('w_init_preds_per_sample_list', w_init_preds_per_sample_list)

                #pos_preds_per_sample = np.mean(w_init_preds_per_sample_list, axis =0)

                #test_samples_preds.append(pos_preds_per_sample)
                test_samples_preds.append(w_init_preds_per_sample_list)

            save_element(test_save_dir, 'test_samples_preds', test_samples_preds)


            return test_samples_preds


def classify_new_samples(experiment_path, new_unlabelled_samples, samples_info_df, ci_level=90, seed_manager = None):
    
    training_save_dir = f'{experiment_path}/training/'
    classification_save_dir = f'{experiment_path}/classification_results/'

    
    #CV_models = load_element(training_save_dir, 'CV_models')
    best_thr = load_element(training_save_dir, 'best_thr')

    
    # === Testing === #

    test_samples_preds = clinical_predict(new_unlabelled_samples = new_unlabelled_samples,
                                                  training_save_dir = training_save_dir,
                                                  test_save_dir = classification_save_dir,
                                                  seed_manager = seed_manager)

    print('test_samples_preds', test_samples_preds)

    seed_manager.save_state(experiment_path)
    samples_ids = get_sample_ids(samples_info_df)

    
    plot_data = prepare_boxplot_data(classification_save_dir, test_samples_preds,  best_thr = best_thr, samples_ids = samples_ids)
    print('plot_data', plot_data)
    show_clinical_boxplots(plot_data = plot_data,
                          save_dir = classification_save_dir, 
                          file_name = 'Positivity_Score_boxplots.pdf',
                          title = None,
                          fold_or_seed = 'Fold')

    
    entropy_df = build_clinical_entropy_df(plot_data) 
    show_clinical_prediction_intervals(entropy_df = entropy_df, 
                                       ci_level=ci_level, 
                                       save_dir = classification_save_dir, 
                                       file_name = 'Empirical_Prediction_Intervals.pdf', 
                                       title = None, 
                                       fold_or_seed = 'Fold')
    
    return plot_data, test_samples_preds, best_thr, samples_ids



def _temp_test_extraction(test_pat, multiple_donations, ALL_DATASETS = None, mem = None):
    (ALL_DATASETS,) = mem.load_variables(['ALL_DATASETS'])

    test_datasets_extracted = donation_extraction(test_pat, multiple_donations, ALL_DATASETS = ALL_DATASETS)
    original_test_datasets, original_test_y = retrieve_labels(test_datasets_extracted, remove=True, flat=True)
    return original_test_datasets, original_test_y



def show_clinical_boxplots(plot_data,
                        save_dir = None, file_name = None, title = None, fold_or_seed = 'Fold'):
    """
    Plots per-sample score distributions as boxplots across all LOPO folds, with per-fold
    threshold lines, blast percentage on the top axis, and misclassification markers.
    """
    sns.set_style("ticks")


    boxplot_data = plot_data['boxplot_data']
    thresholds_list  = plot_data['thr_list']
    num_samples_cum = plot_data['num_samples_cum']
    y_predicted = plot_data['y_predicted']
    ID_labels = plot_data['samples_ID']
    
    # timepoints_labels = [timepoint["True_Label"] for i, timepoint in enumerate(boxplot_data)]
    timepoints_trials_scores = [timepoint["CV_Fold_Preds"] for timepoint in boxplot_data ]
    print('timepoints_trials_scores', timepoints_trials_scores)

    print('ssss')
    if ID_labels:
        x_axis_1_labels = ID_labels[:len(y_predicted)]


    n_box = len(timepoints_trials_scores)
    fig, ax = plt.subplots(figsize=(max(0.5*n_box, 4), 4))

    print('timepoints_trials_scores', timepoints_trials_scores)
    print('x_axis_1_labels', ID_labels)
    # Plot the boxplot on the first axes (ax1)
    bp = ax.boxplot(timepoints_trials_scores, tick_labels =  ID_labels, patch_artist=True,
                                                  showmeans=True,      # shows the mean
                                                  meanline=True, showfliers=False)
    
    ax.set_xticklabels(ID_labels, rotation = 60)
    
    for patch in bp['boxes']:
        patch.set_alpha(0.3)
        patch.set_facecolor('none')

    for whisker in bp['whiskers']:
        whisker.set_alpha(0.3)

    for cap in bp['caps']:
        cap.set_alpha(0.3)

    for median in bp['medians']:
        median.set_visible(False)

    for i, mean in enumerate(bp['means']):
        mean.set_color('red')
        mean.set_linestyle('--')
        mean.set_linewidth(2)
        mean.set_alpha(0.8)
        if i == 0:
            mean.set_label('Mean')

    for s, sample in enumerate(timepoints_trials_scores):
        for p, point in enumerate(sample):
            label = f'i-th {fold_or_seed} Prediction' if s == 0 and p == 0 else None
            ax.scatter(s+1, point, color='grey', label=label, s =10)

    ax.set_xlabel("Samples ID")
    ax.set_ylabel("Positivity Score")

    ax2 = ax.twiny()

    # Make ax2 have the same limits and ticks as ax1
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(ax.get_xticks()) # Positions [1, 2, 3, 4]

    print(len(ax.get_xticks()))
    print(len(y_predicted), y_predicted)
    
    # Set the new labels for the top axis
    ax2.set_xticklabels(y_predicted, fontsize=7)
    ax2.set_xlabel("Predicted Labels")

    # tuned thresholds
    for i, threshold in enumerate(thresholds_list):
        if i == 0:
            x_min = 0.5
        else:
            x_min = i + 0.5
        x_max = num_samples_cum[i] + 0.5
        print(x_max)
        box_label = f'j-th LOPO Threshold' if i == 0 else None

        ax.hlines(y=threshold, xmin=x_min, xmax=x_max, color='red',
               linestyles='solid', label=box_label, linewidth=1.5, alpha = 0.3)

    # default threshold = 0.5
    ax.hlines(y=0.5, xmin=0.5, xmax=x_max, color='black',
               linestyles='dotted', label='Default Threshold = 0.5', linewidth=1.5, alpha = 0.3)
    
    plt.ylim(-0.05, 1.05)
    if title is  None:
        title = "Positivity Score Distribution across samples"

    plt.title(title)
    ax.legend()
    if save_dir:
        if file_name is None:
            file_name = '5.2.clinical_boxplots.pdf'
        fig.savefig(f'{save_dir}/{file_name}', format = 'pdf', bbox_inches='tight')

    plt.show()
    plt.close()


def prepare_boxplot_data(results_save_dir, test_samples_preds, best_thr=None, samples_ids=None):
    arr = np.asarray(test_samples_preds, dtype=float)
    # Forma attesa: (5, s, n_samples, 3)
    n_samples = arr.shape[2]

    if best_thr is None:
        best_thr = 0.5
    if samples_ids is None:
        samples_ids = list(range(n_samples))

    # Per ogni campione sample_idx: appiattisce (5, s, 3) -> lista di 5 * s * 3 valori
    per_sample_all_preds = [
        arr[:, :, sample_idx, :].reshape(-1).tolist()
        for sample_idx in range(n_samples)
    ]

    per_samples_mean_preds = np.array([np.mean(vals) for vals in per_sample_all_preds])
    print('per_samples_mean_preds', per_samples_mean_preds)
    y_predicted = (per_samples_mean_preds > best_thr).astype(int)

    num_samples_cum = [n_samples]
    thr_list = [best_thr]
    boxplot_data = [{'CV_Fold_Preds': vals} for vals in per_sample_all_preds]

    plot_data = {
        'boxplot_data': boxplot_data,
        'thr_list': thr_list,
        'num_samples_cum': num_samples_cum,
        'samples_ID': samples_ids,
        'y_predicted': y_predicted,
    }

    with open(f'{results_save_dir}/plot_data.pkl', 'wb') as f:
        pickle.dump(plot_data, f)

    return plot_data



def build_clinical_entropy_df(plot_data):
    
    prediction_matrix = [sample_preds['CV_Fold_Preds'] for sample_preds in plot_data['boxplot_data']]

    entropy_dict = get_entropies(prediction_matrix)

    samples_id_list  = plot_data['samples_ID']
    entropy_dict['Sample_ID'] = samples_id_list

    pat_ids = [sample_id.split('_')[1] for sample_id in samples_id_list]
    entropy_dict['Pat_ID'] = pat_ids

    thr_list = plot_data['thr_list']
    entropy_dict['Thr'] = thr_list*len(samples_id_list)

    entropy_df = pd.DataFrame(entropy_dict)
    entropy_df['Pred_Label'] = plot_data['y_predicted'] 

    in_interval = (entropy_df['Cred_Int_Low'] <= entropy_df['Thr']) & (
    entropy_df['Thr'] <= entropy_df['Cred_Int_High']
    )
    
    entropy_df['Certain'] = 1 - (in_interval).astype(int)

    return entropy_df

def show_clinical_prediction_intervals(entropy_df, ci_level=90, save_dir=None,
                                     file_name=None, title=None, fold_or_seed='Fold'):
    sns.set_style("ticks")
    df = entropy_df.reset_index(drop=True).copy()

    timepoints_trials_scores = df['Pred_Matrix'].tolist()
    sample_thr = df['Thr'].to_numpy()
    means = df['Mean_Pred'].to_numpy()
    lows = df['Cred_Int_Low'].to_numpy()
    highs = df['Cred_Int_High'].to_numpy()
    x_axis_1_labels = df['Sample_ID'].tolist()

    grouped_df = df.groupby('Pat_ID', sort=False)
    thresholds_list = grouped_df['Thr'].first().tolist()
    num_samples_cum = grouped_df.size().cumsum().tolist()


    
    is_uncertain = 1 - df['Certain'].to_numpy() 
    n_box = len(x_axis_1_labels)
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
    ax.set_ylabel("Positivity Score")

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
