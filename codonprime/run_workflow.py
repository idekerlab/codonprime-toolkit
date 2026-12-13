import os
import itertools
import numpy as np
import torch
from torch import nn
import torch.multiprocessing as mp
from tqdm import tqdm
from .utilities import *
from .model import AnnotEmbeder_InitSeq, AnnotEmbeder_MutSeq, SH_Attention, FeatureEmbAttention, \
                   MLPEmbedder, MLPDecoder, MaskGenerator, init_params_
from .rnn.rnn import RNN_Net
from .transformer.transformer import Transformer_Net

from .dataset import construct_load_dataloaders, construct_load_multiple_dataloaders, compute_correction_type_weight
from .hyperparam import RNNHyperparamConfig, TransformerHyperparamConfig
from .loss import CELoss, BalancedMSELoss,  ScaledMSELoss



def generate_models_config(hyperparam_config, 
                           experiment_options, 
                           loss_func='RMSEloss'):
    
    dataloader_config = {'batch_size': hyperparam_config.batch_size,
                         'num_workers': 0}

    config = {'dataloader_config': dataloader_config,
              'model_config': hyperparam_config,
             }

    # experiment_options = {'experiment_desc',
    #                       'model_name', 
    #                       'input_dim',
    #                       'run_num', 
    #                       'max_timedelta_encoding', 
    #                       'fdtype', 
    #                       'y_col'}

    options = {'num_epochs': hyperparam_config.num_epochs,
               'weight_decay': hyperparam_config.l2_reg,
               'to_gpu':True,
               'loss_func':loss_func
               }

    options.update(experiment_options)

    return config, options

def build_config_map1(trf_tup, experiment_options, loss_func='NPloss'):
    model_name = experiment_options['model_name']

    if(model_name == 'PE_RNN'):
        hyperparam_config = RNNHyperparamConfig(*trf_tup)
    elif(model_name == 'CodonPrime'):
        hyperparam_config = TransformerHyperparamConfig(*trf_tup)
    run_num = -1 
    fdtype = torch.float32
    experiment_options['run_num'] = run_num
    experiment_options['fdtype'] = fdtype
    mconfig, options = generate_models_config(hyperparam_config,
                                              experiment_options,
                                              loss_func=loss_func)
    return mconfig, options

def build_config_map(trf_tup, experiment_options, loss_func='NPloss'):
    model_name = experiment_options['model_name']

    if model_name == 'PE_RNN':
        hyperparam_config = RNNHyperparamConfig(*trf_tup)

    elif model_name in [
        'CodonPrime',
        'PE_transformer',
        'PE_transformer_multi_task'
    ]:
        hyperparam_config = TransformerHyperparamConfig(*trf_tup)

    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    run_num = -1
    fdtype = torch.float32

    experiment_options['run_num'] = run_num
    experiment_options['fdtype'] = fdtype

    mconfig, options = generate_models_config(
        hyperparam_config,
        experiment_options,
        loss_func=loss_func
    )

    return mconfig, options

#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
'''
CodonPrime model
'''
def build_codonPrime_model(model_config, options, fdtype, device):
    models = []

    annot_embed = options.get('annot_embed')
    assemb_opt = options.get('assemb_opt')
    use_seqfeat = options.get('use_seqfeat', True)
    seqfeat_only = options.get('seqfeat_only', False)
    seqlevel_featdim = options.get('seqlevel_featdim')

    if seqfeat_only:
        use_seqfeat = True

    if not seqfeat_only:
        init_annot_embed = AnnotEmbeder_InitSeq(
            embed_dim=model_config.embed_dim,
            annot_embed=annot_embed,
            assemb_opt=assemb_opt
        )

        mut_annot_embed = AnnotEmbeder_MutSeq(
            embed_dim=model_config.embed_dim,
            annot_embed=annot_embed,
            assemb_opt=assemb_opt
        )

        if assemb_opt == 'stack':
            init_embed_dim = model_config.embed_dim + 3 * annot_embed
            mut_embed_dim = model_config.embed_dim + 2 * annot_embed
        else:
            init_embed_dim = mut_embed_dim = model_config.embed_dim

        z_dim = min(init_embed_dim, mut_embed_dim) // 2

        init_encoder = Transformer_Net(
            input_dim=init_embed_dim,
            z_dim=z_dim,
            device=device,
            num_layers=model_config.num_hidden_layers,
            num_heads=model_config.num_heads,
            ff_dim=4 * z_dim,
            dropout=model_config.p_dropout
        )

        mut_encoder = Transformer_Net(
            input_dim=mut_embed_dim,
            z_dim=z_dim,
            device=device,
            num_layers=model_config.num_hidden_layers,
            num_heads=model_config.num_heads,
            ff_dim=4 * z_dim,
            dropout=model_config.p_dropout
        )

        local_featemb_init_attn = FeatureEmbAttention(z_dim)
        local_featemb_mut_attn = FeatureEmbAttention(z_dim)
        global_featemb_init_attn = FeatureEmbAttention(z_dim)
        global_featemb_mut_attn = FeatureEmbAttention(z_dim)

        models += [
            (init_annot_embed, 'init_annot_embed'),
            (mut_annot_embed, 'mut_annot_embed'),
            (init_encoder, 'init_encoder'),
            (mut_encoder, 'mut_encoder'),
            (local_featemb_init_attn, 'local_featemb_init_attn'),
            (local_featemb_mut_attn, 'local_featemb_mut_attn'),
            (global_featemb_init_attn, 'global_featemb_init_attn'),
            (global_featemb_mut_attn, 'global_featemb_mut_attn'),
        ]

    else:
        z_dim = model_config.z_dim

    if use_seqfeat:
        seqlevel_featembeder = MLPEmbedder(
            inp_dim=seqlevel_featdim,
            embed_dim=z_dim,
            mlp_embed_factor=1,
            nonlin_func=model_config.nonlin_func,
            pdropout=model_config.p_dropout,
            num_encoder_units=1
        )

        models.append((seqlevel_featembeder, 'seqlevel_featembeder'))

    decoder_input_dim = (
        z_dim if seqfeat_only
        else 5 * z_dim if use_seqfeat
        else 4 * z_dim
    )

    decoder = MLPDecoder(
        decoder_input_dim,
        embed_dim=z_dim,
        outp_dim=1,
        mlp_embed_factor=2,
        nonlin_func=model_config.nonlin_func,
        pdropout=model_config.p_dropout,
        num_encoder_units=1
    )

    models.append((decoder, 'decoder'))

    return models, z_dim


def forward_codonPrime_model(
    samples_batch,
    models_dict,
    z_dim,
    fdtype,
    device,
    loss_func,
    outcome_indx,
    seqfeat_only,
    use_seqfeat,
    mask_gen,
    requires_grad,
    log1ptransform
):
    # Unpack batch
    (
        X_init_nucl, X_init_proto, X_init_pbs, X_init_rt,
        X_mut_nucl, X_mut_pbs, X_mut_rt,
        x_init_len, x_mut_len,
        seqlevel_feat, y_val, _, b_seqs_id
    ) = samples_batch

    # Move tensors to device
    seqlevel_feat = seqlevel_feat.type(fdtype).to(device)
    y_batch_scaled = y_val.type(fdtype).to(device)
    y_batch_target = torch.log1p(y_batch_scaled[:, outcome_indx]) if log1ptransform else y_batch_scaled[:, outcome_indx]

    # If using only sequence-level features
    if seqfeat_only:
        model_input = models_dict['seqlevel_featembeder'](seqlevel_feat)

    else:
        # === Prepare annotated input embeddings ===
        X_init_batch = models_dict['init_annot_embed'](
            X_init_nucl.to(device),
            X_init_proto.to(device),
            X_init_pbs.to(device),
            X_init_rt.to(device)
        )
        X_mut_batch = models_dict['mut_annot_embed'](
            X_mut_nucl.to(device),
            X_mut_pbs.to(device),
            X_mut_rt.to(device)
        )

        # === Generate padding masks ===
        x_init_m = mask_gen.create_content_mask(
            (X_init_batch.shape[0], X_init_batch.shape[1]),
            x_init_len
        ).to(device)

        x_mut_m = mask_gen.create_content_mask(
            (X_mut_batch.shape[0], X_mut_batch.shape[1]),
            x_mut_len
        ).to(device)

        # === Transformer encoding ===
        _, z_init = models_dict['init_encoder'].forward_complete(
            X_init_batch, x_init_len, requires_grad=requires_grad
        )
        _, z_mut = models_dict['mut_encoder'].forward_complete(
            X_mut_batch, x_mut_len, requires_grad=requires_grad
        )

        # === Prepare attention masks ===
        init_mask = x_init_m[:, :z_init.shape[1]]
        mut_mask = x_mut_m[:, :z_mut.shape[1]]

        # RTT annotations are not binary attention masks.
        rt_init_annot = X_init_rt[:, :z_init.shape[1]].to(device)
        rt_mut_annot = X_mut_rt[:, :z_mut.shape[1]].to(device)
        rt_init_mask = (
            ((rt_init_annot == 1) | (rt_init_annot == 2))
            & init_mask.bool()
        )
        rt_mut_mask = (
            ((rt_mut_annot == 1) | (rt_mut_annot == 2))
            & mut_mask.bool()
        )

        # === Attention pooling ===
        s_init_global, _ = models_dict['global_featemb_init_attn'](z_init, mask=init_mask)
        s_init_local, _ = models_dict['local_featemb_init_attn'](z_init, mask=rt_init_mask)
        s_mut_global, _ = models_dict['global_featemb_mut_attn'](z_mut, mask=mut_mask)
        s_mut_local, _ = models_dict['local_featemb_mut_attn'](z_mut, mask=rt_mut_mask)

        # === Concatenate contextual representations ===
        model_input = torch.cat([
            s_init_global,
            s_init_local,
            s_mut_global,
            s_mut_local
        ], dim=-1)

        if use_seqfeat:
            seq_feat_emb = models_dict['seqlevel_featembeder'](seqlevel_feat)
            model_input = torch.cat([model_input, seq_feat_emb], dim=-1)

    # === Decoder ===
    y_hat_logit = models_dict['decoder'](model_input).squeeze(-1)  # Shape: (B,)
    #decoder_out = models_dict['decoder'](model_input)  # (B, 1)
    #y_hat_logit = models_dict['final_linear'](decoder_out).squeeze(-1)  # (B,)

    # === Loss ===
    loss = loss_func(y_hat_logit, y_batch_target)

    return y_hat_logit, y_batch_target, loss, list(b_seqs_id)


def run_codonPrime(
    data_partition, dsettypes, config, options, wrk_dir,
    state_dict_dir=None, to_gpu=True, gpu_index=0,
    use_seqfeat=True, seqfeat_only=False
):
    import os
    import torch
    import numpy as np
    import torch.nn as nn
    from tqdm import tqdm

    if seqfeat_only:
        use_seqfeat = True

    # --- Setup ---
    pid = str(os.getpid())
    dataloader_config = config['dataloader_config']

    data_loaders, epoch_loss_avgbatch, score_dict, flog_out = construct_load_dataloaders(
        data_partition, dsettypes, dataloader_config, wrk_dir
    )

    device = get_device(to_gpu, gpu_index)
    fdtype = options['fdtype']
    loss_type = options.get('loss_func', 'MSEloss')
    num_epochs = options.get('num_epochs', 50)
    run_num = options.get('run_num')
    model_config = config['model_config']
    target_names = options.get('target_names')
    target_outcome = options.get('target_outcome')
    outcome_indx = target_names.index(target_outcome)
    log1ptransform = options.get('log1ptransform', False)

    # --- Loss function ---
    loss_func_map = {
        'MSEloss': nn.MSELoss(reduction='mean'),
        'RMSEloss': nn.MSELoss(reduction='mean'),
        'L1loss': nn.L1Loss(reduction='mean'),
        'Huberloss': nn.SmoothL1Loss(reduction='mean'),
        'ScaledMSELoss': ScaledMSELoss()
    }

    loss_func = loss_func_map.get(loss_type, nn.MSELoss(reduction='mean'))

    # --- Build model ---
    models, z_dim = build_codonPrime_model(
        model_config, options, fdtype, device
    )

    models_dict = {name: m for m, name in models}

    for m, _ in models:
        init_params_(m)

    # --- Load pretrained state dict if provided ---
    if state_dict_dir:
        for m, name in models:
            ckpt_path = os.path.join(state_dict_dir, f"{name}.pkl")
            m.load_state_dict(
                torch.load(
                    ckpt_path,
                    map_location=device,
                    weights_only=True
                )
            )

    for m, _ in models:
        m.type(fdtype).to(device)

    # --- Optimizer + scheduler ---
    optimizer = None
    scheduler = None
    models_param = None

    if 'train' in data_loaders:
        models_param = [
            p for m, _ in models
            for p in m.parameters()
        ]

        optimizer = torch.optim.AdamW(
            models_param,
            lr=options.get('lr', 1e-4),
            weight_decay=options.get('weight_decay', 1e-4)
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=options.get('lr_factor', 0.5),
            patience=options.get('lr_patience', 5),
            min_lr=options.get('min_lr', 1e-6)
        )

    # --- Output directories ---
    m_state_dict_dir = (
        create_directory(os.path.join(wrk_dir, 'model_statedict'))
        if 'validation' in data_loaders else None
    )

    fig_dir = (
        create_directory(os.path.join(wrk_dir, 'figures'))
        if num_epochs > 1 else None
    )

    config_dir = create_directory(os.path.join(wrk_dir, 'config'))

    ReaderWriter.dump_data(
        config,
        os.path.join(config_dir, 'mconfig.pkl')
    )

    ReaderWriter.dump_data(
        options,
        os.path.join(config_dir, 'exp_options.pkl')
    )

    mask_gen = MaskGenerator()

    print("Training initialized.")
    print(f"Learning rate: {options.get('lr', 1e-4)}")
    print(f"Weight decay: {options.get('weight_decay', 1e-4)}")
    print(f"Scheduler: ReduceLROnPlateau")

    # --- Training / validation / test loop ---
    for epoch in range(num_epochs):

        for dsettype in dsettypes:

            print(f"Epoch {epoch} | Dataset: {dsettype}")

            pred_score = []
            ref_score = []
            seqs_ids_lst = []

            data_loader = data_loaders[dsettype]
            epoch_loss = 0.0
            requires_grad = dsettype == 'train'

            # Switch model mode
            for m, _ in models:
                if requires_grad:
                    m.train()
                else:
                    m.eval()

            for samples_batch in tqdm(data_loader):

                with torch.set_grad_enabled(requires_grad):

                    y_hat_logit, y_batch, loss, b_seqs_id = forward_codonPrime_model(
                        samples_batch,
                        models_dict,
                        z_dim,
                        fdtype,
                        device,
                        loss_func,
                        outcome_indx,
                        seqfeat_only,
                        use_seqfeat,
                        mask_gen,
                        requires_grad,
                        log1ptransform=log1ptransform
                    )

                    if requires_grad:
                        optimizer.zero_grad()
                        loss.backward()

                        torch.nn.utils.clip_grad_norm_(
                            models_param,
                            max_norm=options.get('grad_clip_norm', 1.0)
                        )

                        optimizer.step()

                pred_score.extend(
                    torch.as_tensor(y_hat_logit).detach().cpu().tolist()
                )

                ref_score.extend(
                    torch.as_tensor(y_batch).detach().cpu().tolist()
                )

                seqs_ids_lst.extend(b_seqs_id)
                epoch_loss += loss.item()

            # --- End of epoch processing ---
            epoch_avg_loss = epoch_loss / len(data_loader)
            epoch_loss_avgbatch[dsettype].append(epoch_avg_loss)

            pred_np = np.asarray(pred_score, dtype=np.float64)
            ref_np = np.asarray(ref_score, dtype=np.float64)

            if log1ptransform:
                pred_for_metrics = np.expm1(pred_np)
                ref_for_metrics = np.expm1(ref_np)
            else:
                pred_for_metrics = pred_np
                ref_for_metrics = ref_np

            modelscore = perfmetric_report_cont(
                pred_for_metrics.tolist(),
                ref_for_metrics.tolist(),
                epoch_avg_loss,
                epoch,
                flog_out[dsettype]
            )

            print('modelscore.spearman_corr:', modelscore.spearman_corr)
            print('modelscore.pearson_corr:', modelscore.pearson_corr)
            print('epoch_avg_loss:', epoch_avg_loss)

            # --- Scheduler step: only after validation ---
            if dsettype == 'validation' and scheduler is not None:
                scheduler.step(epoch_avg_loss)

                current_lr = optimizer.param_groups[0]['lr']
                print(f"Current learning rate: {current_lr}")

            # --- Save best model ---
            perf = modelscore.spearman_corr

            if perf > score_dict[dsettype].spearman_corr:

                score_dict[dsettype] = modelscore

                if dsettype == 'validation' and m_state_dict_dir:

                    for m, m_name in models:
                        torch.save(
                            m.state_dict(),
                            os.path.join(
                                m_state_dict_dir,
                                f'{m_name}.pkl'
                            )
                        )

                    ReaderWriter.dump_data(
                        {'epoch': epoch + 1},
                        os.path.join(
                            m_state_dict_dir,
                            'best_epoch.pkl'
                        )
                    )

                if dsettype in {'test', 'validation'}:

                    predictions_df = build_predictions_df(
                        seqs_ids_lst,
                        ref_for_metrics.tolist(),
                        pred_for_metrics.tolist(),
                        target_names
                    )

                    predictions_df.to_csv(
                        os.path.join(
                            wrk_dir,
                            f'predictions_{dsettype}.csv'
                        )
                    )

    # --- Plot loss curves ---
    if num_epochs > 1 and fig_dir is not None:

        for dsettype in epoch_loss_avgbatch:

            plot_xy(
                np.arange(num_epochs),
                epoch_loss_avgbatch[dsettype],
                'number of epochs',
                f'{loss_type} loss',
                'epoch batch average loss',
                dsettype,
                fig_dir
            )

    dump_dict_content(
        score_dict,
        list(score_dict.keys()),
        'score',
        wrk_dir
    )

def run_codonPrime2(
    data_partition, dsettypes, config, options, wrk_dir,
    state_dict_dir=None, to_gpu=True, gpu_index=0,
    use_seqfeat=True, seqfeat_only=False
):
    import os
    import torch
    import numpy as np
    import torch.nn as nn
    from tqdm import tqdm

    if seqfeat_only:
        use_seqfeat = True

    # --- Setup ---
    pid = str(os.getpid())
    dataloader_config = config['dataloader_config']
    data_loaders, epoch_loss_avgbatch, score_dict, flog_out = construct_load_dataloaders(
        data_partition, dsettypes, dataloader_config, wrk_dir
    )

    device = get_device(to_gpu, gpu_index)
    fdtype = options['fdtype']
    loss_type = options.get('loss_func', 'mse')
    num_epochs = options.get('num_epochs', 50)
    run_num = options.get('run_num')
    model_config = config['model_config']
    model_name = options['model_name']
    target_names = options.get('target_names')
    target_outcome = options.get('target_outcome')
    outcome_indx = target_names.index(target_outcome)
    log1ptransform = options.get('log1ptransform', False)

    # --- Loss function ---
    loss_func_map = {
        'MSEloss': nn.MSELoss(reduction='mean'),
        'RMSEloss': nn.MSELoss(reduction='mean'),  # Note: actually still MSE
        'L1loss': nn.L1Loss(reduction='mean'),
        'Huberloss': nn.SmoothL1Loss(reduction='mean'),
        'ScaledMSELoss': ScaledMSELoss()
    }
    loss_func = loss_func_map.get(loss_type, nn.MSELoss(reduction='mean'))

    # --- Build model ---
    models, z_dim = build_codonPrime_model(model_config, options, fdtype, device)
    models_dict = {name: m for m, name in models}
    for m, _ in models:
        init_params_(m)

    if state_dict_dir:
        for m, name in models:
            m.load_state_dict(
                torch.load(os.path.join(state_dict_dir, f"{name}.pkl"),
                           map_location=device, weights_only=True)
            )

    for m, _ in models:
        m.type(fdtype).to(device)

    # --- Optimizer + scheduler ---
    if 'train' in data_loaders:
        num_iter = len(data_loaders['train'])
        models_param = [p for m, _ in models for p in m.parameters()]
        optimizer = torch.optim.Adam(
            models_param, weight_decay=options.get('weight_decay', 1e-4), lr=3e-4
        )
        cyc_scheduler = torch.optim.lr_scheduler.CyclicLR(
            optimizer, base_lr=1e-4, max_lr=3e-4,  #base_lr=3e-4, max_lr=1.5e-3,
            step_size_up=int(np.ceil(5 * num_iter)),
            mode='triangular', cycle_momentum=False
        )

    # --- Output dirs ---
    m_state_dict_dir = create_directory(os.path.join(wrk_dir, 'model_statedict')) if 'validation' in data_loaders else None
    fig_dir = create_directory(os.path.join(wrk_dir, 'figures')) if num_epochs > 1 else None
    config_dir = create_directory(os.path.join(wrk_dir, 'config'))
    ReaderWriter.dump_data(config, os.path.join(config_dir, 'mconfig.pkl'))
    ReaderWriter.dump_data(options, os.path.join(config_dir, 'exp_options.pkl'))

    mask_gen = MaskGenerator()
    print("Training initialized.")

    # --- Training loop ---
    for epoch in range(num_epochs):
        for dsettype in dsettypes:
            print(f"Epoch {epoch} | Dataset: {dsettype}")
            pred_score, ref_score, seqs_ids_lst = [], [], []
            data_loader = data_loaders[dsettype]
            epoch_loss = 0.
            requires_grad = (dsettype == 'train')

            for m, _ in models:
                m.train() if requires_grad else m.eval()

            for samples_batch in tqdm(data_loader):
                y_hat_logit, y_batch, loss, b_seqs_id = forward_codonPrime_model(
                    samples_batch, models_dict, z_dim, fdtype, device,
                    loss_func, outcome_indx, seqfeat_only, use_seqfeat,
                    mask_gen, requires_grad, log1ptransform=log1ptransform
                )

                if requires_grad:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(models_param, max_norm=1.0)
                    optimizer.step()
                    cyc_scheduler.step()

                pred_score.extend(torch.as_tensor(y_hat_logit).detach().cpu().tolist())
                ref_score.extend(torch.as_tensor(y_batch).detach().cpu().tolist())
                seqs_ids_lst.extend(b_seqs_id)
                epoch_loss += loss.item()

            # --- End of epoch processing ---
            pred_np = np.asarray(pred_score, dtype=np.float64)
            ref_np  = np.asarray(ref_score, dtype=np.float64)

            if log1ptransform:
                # Optional: uncomment clipping if worried about extreme values
                # pred_np = np.clip(pred_np, -20.0, 20.0)
                # ref_np  = np.clip(ref_np,  -20.0, 20.0)
                pred_for_metrics = np.expm1(pred_np)
                ref_for_metrics  = np.expm1(ref_np)
            else:
                pred_for_metrics = pred_np
                ref_for_metrics  = ref_np

            epoch_loss_avgbatch[dsettype].append(epoch_loss / len(data_loader))

            modelscore = perfmetric_report_cont(
                pred_for_metrics.tolist(),
                ref_for_metrics.tolist(),
                epoch_loss_avgbatch[dsettype][-1],
                epoch, flog_out[dsettype]
            )

            perf = modelscore.spearman_corr
            print('modelscore.spearman_corr:', modelscore.spearman_corr)
            print('modelscore.pearson_corr:', modelscore.pearson_corr)

            # --- Save best model ---
            if perf > score_dict[dsettype].spearman_corr:
                score_dict[dsettype] = modelscore
                if dsettype == 'validation' and m_state_dict_dir:
                    for m, m_name in models:
                        torch.save(m.state_dict(), os.path.join(m_state_dict_dir, f'{m_name}.pkl'))
                    ReaderWriter.dump_data({'epoch': epoch + 1}, os.path.join(m_state_dict_dir, 'best_epoch.pkl'))

                if dsettype in {'test', 'validation'}:
                    predictions_df = build_predictions_df(
                        seqs_ids_lst, ref_for_metrics.tolist(),
                        pred_for_metrics.tolist(), target_names
                    )
                    predictions_df.to_csv(os.path.join(wrk_dir, f'predictions_{dsettype}.csv'))

    # --- Plot training loss ---
    if num_epochs > 1:
        for dsettype in epoch_loss_avgbatch:
            plot_xy(
                np.arange(num_epochs),
                epoch_loss_avgbatch[dsettype],
                'number of epochs', f'{loss_type} loss',
                'epoch batch average loss',
                dsettype, fig_dir
            )

    dump_dict_content(score_dict, list(score_dict.keys()), 'score', wrk_dir)


def train_val_run_codonPrime_per_fold(
    data_partition,
    config_map,
    train_val_dir,
    gpu_index,
    run_num,
    statedict_dir=None,
    num_epochs=20,
    use_seqfeat=True
):
    """
    Run codonPrime training/validation on a single fold's data.

    Args:
        data_partition (dict): A single fold's data partition (train/validation).
        config_map (tuple): Tuple of (mconfig, options).
        train_val_dir (str): Root directory to save experiment results.
        gpu_index (int): Index of GPU to use.
        run_num (int): Fold/run number.
        statedict_dir (str, optional): Path to model checkpoint.
        num_epochs (int): Number of training epochs.
        use_seqfeat (bool): Whether to use sequence-level features.
    """
    dsettypes = ['train', 'validation']
    mconfig, options = config_map

    options['num_epochs'] = num_epochs
    options['train_flag'] = True
    options['use_seqfeat'] = use_seqfeat
    options['run_num'] = run_num

    # Fold-aware working directory
    wrk_dir = train_val_dir
    os.makedirs(wrk_dir, exist_ok=True)

    # Optional model checkpoint
    if statedict_dir is not None:
        state_dict_pth = os.path.join(statedict_dir, 'train_val', f'run_{run_num}', 'model_statedict')
        print(f'[INFO] Using checkpoint: {state_dict_pth}')
    else:
        state_dict_pth = None

    # Run training
    if options.get('model_name') == 'CodonPrime':
        run_codonPrime(
            data_partition=data_partition,
            dsettypes=dsettypes,
            config=mconfig,
            options=options,
            wrk_dir=wrk_dir,
            state_dict_dir=state_dict_pth,
            to_gpu=True,
            gpu_index=gpu_index,
            use_seqfeat=use_seqfeat
        )


def test_run_codonPrime_per_fold(
    data_partition,
    config_map,
    train_val_dir,
    test_dir,
    run_num,
    gpu_index,
    num_epochs=1,
    use_seqfeat=True
):
    dsettypes = ['test']
    mconfig, options = config_map
    options['num_epochs'] = num_epochs
    options['train_flag'] = False
    options['use_seqfeat'] = use_seqfeat
    options['run_num'] = run_num

    train_dir = train_val_dir
    if not os.path.exists(train_dir):
        print(f'WARNING: train dir not found: {train_dir}')
        return

    state_dict_pth = os.path.join(train_dir, 'model_statedict')
    test_wrk_dir = test_dir
    os.makedirs(test_wrk_dir, exist_ok=True)

    if options.get('model_name') == 'CodonPrime':
        run_codonPrime(
            data_partition=data_partition,
            dsettypes=dsettypes,
            config=mconfig,
            options=options,
            wrk_dir=test_wrk_dir,
            state_dict_dir=state_dict_pth,
            to_gpu=True,
            gpu_index=gpu_index,
            use_seqfeat=use_seqfeat
        )

def train_val_run_codonPrime(datatensor_partitions, config_map, train_val_dir, run_gpu_map, statedict_dir=None, num_epochs=20, use_seqfeat = True, seqfeat_only=False):
    dsettypes = ['train', 'validation']
    mconfig, options = config_map
    options['num_epochs'] = num_epochs  # override number of epochs using user specified value
    options['train_flag'] = True
    options['use_seqfeat'] = use_seqfeat
    options['seqfeat_only'] = seqfeat_only

    for run_num in datatensor_partitions:
        options['run_num'] = run_num
        data_partition = datatensor_partitions[run_num]
        path = os.path.join(train_val_dir, 'train_val', f'run_{run_num}')
        wrk_dir = create_directory(path)
        config_num = os.path.basename(train_val_dir)
        print(f'config_{config_num}')

        if statedict_dir is not None:
            state_dict_pth = os.path.join(statedict_dir, 'train_val', f'run_{run_num}', 'model_statedict')
            print('state_dict_pth:', state_dict_pth)

        if options.get('model_name') == 'CodonPrime':
            run_codonPrime(data_partition,
                                    dsettypes,
                                    mconfig,
                                    options,
                                    wrk_dir,
                                    state_dict_dir=None,
                                    to_gpu=True,
                                    gpu_index=run_gpu_map[run_num],
                                    use_seqfeat = use_seqfeat,
                                    seqfeat_only=seqfeat_only)

def test_run_codonPrime(datatensor_partitions, config_map, train_val_dir, test_dir, run_gpu_map, num_epochs=1, use_seqfeat = True, seqfeat_only=False):
    dsettypes = ['test']
    mconfig, options = config_map
    options['num_epochs'] = num_epochs
    options['train_flag'] = False
    options['use_seqfeat'] = use_seqfeat

    for run_num in datatensor_partitions:
        options['run_num'] = run_num
        data_partition = datatensor_partitions[run_num]
        train_dir = create_directory(os.path.join(train_val_dir, 'train_val', f'run_{run_num}'))

        if os.path.exists(train_dir):
            state_dict_pth = os.path.join(train_dir, 'model_statedict')
            path = os.path.join(test_dir, 'test', f'run_{run_num}')
            test_wrk_dir = create_directory(path)

            if options.get('model_name') == 'CodonPrime':
                run_codonPrime(data_partition,
                                        dsettypes,
                                        mconfig,
                                        options,
                                        test_wrk_dir,
                                        state_dict_dir=state_dict_pth,
                                        to_gpu=True,
                                        gpu_index=run_gpu_map[run_num],
                                        use_seqfeat = use_seqfeat,
                                        seqfeat_only = seqfeat_only)
        else:
            print(f'WARNING: train dir not found: {path}')


def fine_tune_run_codonPrime(
    datatensor_partitions,
    config_map,
    fine_tune_dir,
    pretrained_dir,
    run_gpu_map,
    num_epochs=20,
    use_seqfeat=True,
    trainable_layernames=None,
):
    """
    Fine-tune CodonPrime from pretrained checkpoints.

    pretrained_dir should be:
        .../experiments/<pretrained_exp>/MSEloss

    Expected pretrained structure:
        pretrained_dir/train_val/run_0/model_statedict/
        pretrained_dir/train_val/run_1/model_statedict/
        ...

    Output structure:
        fine_tune_dir/train_val/run_0/
        fine_tune_dir/train_val/run_1/
        ...
    """

    dsettypes = ["train", "validation"]
    mconfig, options = config_map

    options["num_epochs"] = num_epochs
    options["train_flag"] = True
    options["use_seqfeat"] = use_seqfeat

    if trainable_layernames is None:
        trainable_layernames = [
            "local_featemb_init_attn",
            "local_featemb_mut_attn",
            "global_featemb_init_attn",
            "global_featemb_mut_attn",
            "seqlevel_featembeder",
            "decoder",
        ]

    options["trainable_layernames"] = trainable_layernames

    for run_num in datatensor_partitions:

        print("\n" + "=" * 80)
        print(f"Fine-tuning CodonPrime run_{run_num}")
        print("=" * 80)

        options["run_num"] = run_num
        data_partition = datatensor_partitions[run_num]

        wrk_dir = create_directory(
            os.path.join(
                fine_tune_dir,
                "train_val",
                f"run_{run_num}"
            )
        )

        state_dict_pth = os.path.join(
            pretrained_dir,
            "train_val",
            f"run_{run_num}",
            "model_statedict"
        )

        if not os.path.isdir(state_dict_pth):
            raise FileNotFoundError(
                f"Missing pretrained checkpoint for run_{run_num}: "
                f"{state_dict_pth}"
            )

        print("Loading pretrained model from:")
        print(state_dict_pth)

        print("Trainable layers:")
        print(trainable_layernames)

        if options.get("model_name") != "CodonPrime":
            raise ValueError(
                f"Expected model_name='CodonPrime', got {options.get('model_name')}"
            )

        run_codonPrime_finetune(
            data_partition=data_partition,
            dsettypes=dsettypes,
            config=mconfig,
            options=options,
            wrk_dir=wrk_dir,
            state_dict_dir=state_dict_pth,
            to_gpu=True,
            gpu_index=run_gpu_map[run_num],
            use_seqfeat=use_seqfeat,
        )

def run_codonPrime_finetune2(   #No distillation
    data_partition,
    dsettypes,
    config,
    options,
    wrk_dir,
    state_dict_dir=None,
    to_gpu=True,
    gpu_index=0,
    use_seqfeat=True,
    seqfeat_only=False,
):
    import os
    import torch
    import numpy as np
    import torch.nn as nn
    from tqdm import tqdm

    if seqfeat_only:
        use_seqfeat = True

    pid = str(os.getpid())

    # --------------------------------------------------
    # Data loaders
    # --------------------------------------------------
    dataloader_config = config["dataloader_config"]

    data_loaders, epoch_loss_avgbatch, score_dict, flog_out = (
        construct_load_dataloaders(
            data_partition,
            dsettypes,
            dataloader_config,
            wrk_dir,
        )
    )

    # --------------------------------------------------
    # Setup
    # --------------------------------------------------
    device = get_device(to_gpu, gpu_index)
    fdtype = options["fdtype"]
    loss_type = options.get("loss_func", "MSEloss")
    num_epochs = options.get("num_epochs", 50)
    run_num = options.get("run_num")
    model_config = config["model_config"]

    target_names = options.get("target_names")
    target_outcome = options.get("target_outcome")
    outcome_indx = target_names.index(target_outcome)

    log1ptransform = options.get("log1ptransform", False)

    trainable_layernames = options.get(
        "trainable_layernames",
        [
            "local_featemb_init_attn",
            "local_featemb_mut_attn",
            "global_featemb_init_attn",
            "global_featemb_mut_attn",
            "seqlevel_featembeder",
            "decoder",
        ],
    )

    print("loss_type:", loss_type)
    print("trainable_layernames:", trainable_layernames)

    # --------------------------------------------------
    # Loss
    # --------------------------------------------------
    loss_func_map = {
        "MSEloss": nn.MSELoss(reduction="mean"),
        "RMSEloss": nn.MSELoss(reduction="mean"),
        "L1loss": nn.L1Loss(reduction="mean"),
        "Huberloss": nn.SmoothL1Loss(reduction="mean"),
        "ScaledMSELoss": ScaledMSELoss(),
    }

    loss_func = loss_func_map.get(
        loss_type,
        nn.MSELoss(reduction="mean"),
    )

    # --------------------------------------------------
    # Build model
    # --------------------------------------------------
    models, z_dim = build_codonPrime_model(
        model_config,
        options,
        fdtype,
        device,
    )

    models_dict = {name: m for m, name in models}

    # initialize first; then load pretrained state dict
    for m, _ in models:
        init_params_(m)

    # --------------------------------------------------
    # Load pretrained weights
    # --------------------------------------------------
    if state_dict_dir is None:
        raise ValueError("state_dict_dir is required for fine-tuning.")

    print("Loading pretrained weights from:")
    print(state_dict_dir)

    for m, m_name in models:
        ckpt_path = os.path.join(state_dict_dir, f"{m_name}.pkl")

        if not os.path.exists(ckpt_path):
            print(f"[WARNING] Missing checkpoint for {m_name}: {ckpt_path}")
            print(f"[WARNING] Skipping {m_name}")
            continue

        print("Loading:", ckpt_path)

        try:
            ckpt = torch.load(
                ckpt_path,
                map_location=device,
                weights_only=True,
            )
        except TypeError:
            ckpt = torch.load(
                ckpt_path,
                map_location=device,
            )

        try:
            m.load_state_dict(ckpt)
        except RuntimeError as e:
            print(f"[WARNING] Could not fully load {m_name}:")
            print(e)

            model_dict = m.state_dict()
            matched_dict = {
                k: v
                for k, v in ckpt.items()
                if k in model_dict and v.shape == model_dict[k].shape
            }

            model_dict.update(matched_dict)
            m.load_state_dict(model_dict)

            print(
                f"[INFO] Partially loaded {len(matched_dict)} "
                f"matching tensors for {m_name}"
            )

    # --------------------------------------------------
    # Move to device
    # --------------------------------------------------
    for m, _ in models:
        m.type(fdtype).to(device)

    # --------------------------------------------------
    # Freeze layers
    # --------------------------------------------------
    for m, _ in models:
        for p in m.parameters():
            p.requires_grad = False

    for m, m_name in models:
        if m_name in trainable_layernames:
            for p in m.parameters():
                p.requires_grad = True

    print("Trainable parameter counts:")

    for m, m_name in models:
        n_trainable = sum(
            p.numel() for p in m.parameters() if p.requires_grad
        )
        print(f"{m_name}: trainable params = {n_trainable}")

    # IMPORTANT:
    # Use original leaf nn.Parameter objects directly.
    # Do NOT use p.to(device), p.type(), or transformed tensors here.
    models_param = [
        p
        for m, _ in models
        for p in m.parameters()
        if p.requires_grad
    ]

    if len(models_param) == 0:
        raise ValueError(
            "No trainable parameters found. "
            "Check trainable_layernames."
        )

    # --------------------------------------------------
    # Optimizer and scheduler
    # --------------------------------------------------
    optimizer = None
    cyc_scheduler = None

    if "train" in data_loaders:
        weight_decay = options.get("weight_decay", 1e-4)
        num_iter = len(data_loaders["train"])

        base_lr = options.get("fine_tune_lr", 1e-5)
        max_lr = options.get("fine_tune_max_lr", 5 * base_lr)

        optimizer = torch.optim.Adam(
            models_param,
            lr=base_lr,
            weight_decay=weight_decay,
        )

        cyc_scheduler = torch.optim.lr_scheduler.CyclicLR(
            optimizer,
            base_lr=base_lr,
            max_lr=max_lr,
            step_size_up=int(np.ceil(5 * num_iter)),
            mode="triangular",
            cycle_momentum=False,
        )

        print("Fine-tuning optimizer initialized.")
        print("base_lr:", base_lr)
        print("max_lr:", max_lr)
        print("weight_decay:", weight_decay)

    # --------------------------------------------------
    # Output directories
    # --------------------------------------------------
    m_state_dict_dir = None
    if "validation" in data_loaders:
        m_state_dict_dir = create_directory(
            os.path.join(wrk_dir, "model_statedict")
        )

    fig_dir = None
    if num_epochs > 1:
        fig_dir = create_directory(
            os.path.join(wrk_dir, "figures")
        )

    config_dir = create_directory(
        os.path.join(wrk_dir, "config")
    )

    ReaderWriter.dump_data(
        config,
        os.path.join(config_dir, "mconfig.pkl"),
    )

    ReaderWriter.dump_data(
        options,
        os.path.join(config_dir, "exp_options.pkl"),
    )

    mask_gen = MaskGenerator()

    # --------------------------------------------------
    # Train / validation loop
    # --------------------------------------------------
    for epoch in range(num_epochs):

        for dsettype in dsettypes:

            print(
                "device: {} | experiment_desc: {} | run_num: {} | "
                "epoch: {} | dsettype: {} | pid: {}".format(
                    device,
                    options.get("experiment_desc"),
                    run_num,
                    epoch,
                    dsettype,
                    pid,
                )
            )

            pred_score = []
            ref_score = []
            seqs_ids_lst = []

            data_loader = data_loaders[dsettype]
            epoch_loss = 0.0
            requires_grad = dsettype == "train"

            for m, _ in models:
                if requires_grad:
                    m.train()
                else:
                    m.eval()

            for samples_batch in tqdm(data_loader):

                with torch.set_grad_enabled(requires_grad):

                    y_hat_logit, y_batch, loss, b_seqs_id = (
                        forward_codonPrime_model(
                            samples_batch,
                            models_dict,
                            z_dim,
                            fdtype,
                            device,
                            loss_func,
                            outcome_indx,
                            seqfeat_only,
                            use_seqfeat,
                            mask_gen,
                            requires_grad,
                            log1ptransform=log1ptransform,
                        )
                    )

                    if requires_grad:
                        optimizer.zero_grad()
                        loss.backward()

                        torch.nn.utils.clip_grad_norm_(
                            models_param,
                            max_norm=options.get("grad_clip_norm", 1.0),
                        )

                        optimizer.step()

                        if cyc_scheduler is not None:
                            cyc_scheduler.step()

                pred_score.extend(
                    torch.as_tensor(y_hat_logit)
                    .detach()
                    .cpu()
                    .tolist()
                )

                ref_score.extend(
                    torch.as_tensor(y_batch)
                    .detach()
                    .cpu()
                    .tolist()
                )

                seqs_ids_lst.extend(b_seqs_id)
                epoch_loss += loss.item()

            # --------------------------------------------------
            # Metrics
            # --------------------------------------------------
            epoch_avg_loss = epoch_loss / len(data_loader)
            epoch_loss_avgbatch[dsettype].append(epoch_avg_loss)

            pred_np = np.asarray(pred_score, dtype=np.float64)
            ref_np = np.asarray(ref_score, dtype=np.float64)

            if log1ptransform:
                pred_for_metrics = np.expm1(pred_np)
                ref_for_metrics = np.expm1(ref_np)
            else:
                pred_for_metrics = pred_np
                ref_for_metrics = ref_np

            modelscore = perfmetric_report_cont(
                pred_for_metrics.tolist(),
                ref_for_metrics.tolist(),
                epoch_avg_loss,
                epoch,
                flog_out[dsettype],
            )

            perf = modelscore.spearman_corr

            print("epoch_avg_loss:", epoch_avg_loss)
            print("modelscore.spearman_corr:", modelscore.spearman_corr)
            print("modelscore.pearson_corr:", modelscore.pearson_corr)

            # --------------------------------------------------
            # Save best model
            # --------------------------------------------------
            if perf > score_dict[dsettype].spearman_corr:

                score_dict[dsettype] = modelscore

                if dsettype == "validation" and m_state_dict_dir:
                    for m, m_name in models:
                        torch.save(
                            m.state_dict(),
                            os.path.join(
                                m_state_dict_dir,
                                f"{m_name}.pkl",
                            ),
                        )

                    ReaderWriter.dump_data(
                        {"epoch": epoch + 1},
                        os.path.join(
                            m_state_dict_dir,
                            "best_epoch.pkl",
                        ),
                    )

                if dsettype in {"validation", "test"}:
                    predictions_df = build_predictions_df(
                        seqs_ids_lst,
                        ref_for_metrics.tolist(),
                        pred_for_metrics.tolist(),
                        target_names,
                    )

                    predictions_df.to_csv(
                        os.path.join(
                            wrk_dir,
                            f"predictions_{dsettype}.csv",
                        )
                    )

    # --------------------------------------------------
    # Plot loss
    # --------------------------------------------------
    if num_epochs > 1 and fig_dir is not None:
        for dsettype in epoch_loss_avgbatch:
            plot_xy(
                np.arange(num_epochs),
                epoch_loss_avgbatch[dsettype],
                "number of epochs",
                f"{loss_type} loss",
                "epoch batch average loss",
                dsettype,
                fig_dir,
            )

    dump_dict_content(
        score_dict,
        list(score_dict.keys()),
        "score",
        wrk_dir,
    )


def run_codonPrime_finetune(
    data_partition,
    dsettypes,
    config,
    options,
    wrk_dir,
    state_dict_dir=None,
    to_gpu=True,
    gpu_index=0,
    use_seqfeat=True,
    seqfeat_only=False,
):
    import os
    import torch
    import numpy as np
    import torch.nn as nn
    from tqdm import tqdm

    seqfeat_only = options.get("seqfeat_only", seqfeat_only)

    if seqfeat_only:
        use_seqfeat = True

    pid = str(os.getpid())

    # --------------------------------------------------
    # Data loaders
    # --------------------------------------------------
    dataloader_config = config["dataloader_config"]

    data_loaders, epoch_loss_avgbatch, score_dict, flog_out = (
        construct_load_dataloaders(
            data_partition,
            dsettypes,
            dataloader_config,
            wrk_dir,
        )
    )

    # --------------------------------------------------
    # Setup
    # --------------------------------------------------
    device = get_device(to_gpu, gpu_index)
    fdtype = options["fdtype"]
    loss_type = options.get("loss_func", "MSEloss")
    num_epochs = options.get("num_epochs", 50)
    run_num = options.get("run_num")
    model_config = config["model_config"]

    target_names = options.get("target_names")
    target_outcome = options.get("target_outcome")
    outcome_indx = target_names.index(target_outcome)

    log1ptransform = options.get("log1ptransform", False)

    trainable_layernames = options.get(
        "trainable_layernames",
        [
            "local_featemb_init_attn",
            "local_featemb_mut_attn",
            "global_featemb_init_attn",
            "global_featemb_mut_attn",
            "seqlevel_featembeder",
            "decoder",
        ],
    )

    distill_lambda = options.get("distill_lambda", 0.1)
    use_distillation = options.get("use_distillation", True)

    print("loss_type:", loss_type)
    print("trainable_layernames:", trainable_layernames)
    print("use_distillation:", use_distillation)
    print("distill_lambda:", distill_lambda)
    print("seqfeat_only:", seqfeat_only)
    print("use_seqfeat:", use_seqfeat)

    # --------------------------------------------------
    # Loss
    # --------------------------------------------------
    loss_func_map = {
        "MSEloss": nn.MSELoss(reduction="mean"),
        "RMSEloss": nn.MSELoss(reduction="mean"),
        "L1loss": nn.L1Loss(reduction="mean"),
        "Huberloss": nn.SmoothL1Loss(reduction="mean"),
        "ScaledMSELoss": ScaledMSELoss(),
    }

    loss_func = loss_func_map.get(
        loss_type,
        nn.MSELoss(reduction="mean"),
    )

    distill_loss_func = nn.MSELoss(reduction="mean")

    # --------------------------------------------------
    # Build student model
    # --------------------------------------------------
    models, z_dim = build_codonPrime_model(
        model_config,
        options,
        fdtype,
        device,
    )

    models_dict = {name: m for m, name in models}

    for m, _ in models:
        init_params_(m)

    # --------------------------------------------------
    # Load pretrained weights into student
    # --------------------------------------------------
    if state_dict_dir is None:
        raise ValueError("state_dict_dir is required for fine-tuning.")

    print("Loading pretrained weights into student from:")
    print(state_dict_dir)

    for m, m_name in models:
        ckpt_path = os.path.join(state_dict_dir, f"{m_name}.pkl")

        if not os.path.exists(ckpt_path):
            print(f"[WARNING] Missing checkpoint for {m_name}: {ckpt_path}")
            print(f"[WARNING] Skipping student load for {m_name}")
            continue

        print("Student loading:", ckpt_path)

        try:
            ckpt = torch.load(
                ckpt_path,
                map_location=device,
                weights_only=True,
            )
        except TypeError:
            ckpt = torch.load(
                ckpt_path,
                map_location=device,
            )

        try:
            m.load_state_dict(ckpt)
        except RuntimeError as e:
            print(f"[WARNING] Could not fully load student {m_name}:")
            print(e)

            model_dict = m.state_dict()
            matched_dict = {
                k: v
                for k, v in ckpt.items()
                if k in model_dict and v.shape == model_dict[k].shape
            }

            model_dict.update(matched_dict)
            m.load_state_dict(model_dict)

            print(
                f"[INFO] Partially loaded {len(matched_dict)} "
                f"matching tensors for student {m_name}"
            )

    # --------------------------------------------------
    # Build frozen teacher model
    # --------------------------------------------------
    teacher_models = None
    teacher_models_dict = None
    teacher_z_dim = None

    if use_distillation:
        teacher_models, teacher_z_dim = build_codonPrime_model(
            model_config,
            options,
            fdtype,
            device,
        )

        teacher_models_dict = {
            name: m for m, name in teacher_models
        }

        print("Loading pretrained weights into frozen teacher from:")
        print(state_dict_dir)

        for tm, tm_name in teacher_models:
            ckpt_path = os.path.join(state_dict_dir, f"{tm_name}.pkl")

            if not os.path.exists(ckpt_path):
                print(f"[WARNING] Missing teacher checkpoint for {tm_name}: {ckpt_path}")
                print(f"[WARNING] Skipping teacher load for {tm_name}")
                continue

            print("Teacher loading:", ckpt_path)

            try:
                ckpt = torch.load(
                    ckpt_path,
                    map_location=device,
                    weights_only=True,
                )
            except TypeError:
                ckpt = torch.load(
                    ckpt_path,
                    map_location=device,
                )

            try:
                tm.load_state_dict(ckpt)
            except RuntimeError as e:
                print(f"[WARNING] Could not fully load teacher {tm_name}:")
                print(e)

                teacher_dict = tm.state_dict()
                matched_dict = {
                    k: v
                    for k, v in ckpt.items()
                    if k in teacher_dict and v.shape == teacher_dict[k].shape
                }

                teacher_dict.update(matched_dict)
                tm.load_state_dict(teacher_dict)

                print(
                    f"[INFO] Partially loaded {len(matched_dict)} "
                    f"matching tensors for teacher {tm_name}"
                )

    # --------------------------------------------------
    # Move models to device
    # --------------------------------------------------
    for m, _ in models:
        m.type(fdtype).to(device)

    if use_distillation:
        for tm, _ in teacher_models:
            tm.type(fdtype).to(device)
            tm.eval()
            for p in tm.parameters():
                p.requires_grad = False

    # --------------------------------------------------
    # Freeze student layers
    # --------------------------------------------------
    for m, _ in models:
        for p in m.parameters():
            p.requires_grad = False

    for m, m_name in models:
        if m_name in trainable_layernames:
            for p in m.parameters():
                p.requires_grad = True

    print("Student trainable parameter counts:")

    for m, m_name in models:
        n_trainable = sum(
            p.numel() for p in m.parameters() if p.requires_grad
        )
        print(f"{m_name}: trainable params = {n_trainable}")

    models_param = [
        p
        for m, _ in models
        for p in m.parameters()
        if p.requires_grad
    ]

    if len(models_param) == 0:
        raise ValueError(
            "No trainable parameters found. "
            "Check trainable_layernames."
        )

    # --------------------------------------------------
    # Optimizer and scheduler
    # --------------------------------------------------
    optimizer = None
    cyc_scheduler = None

    if "train" in data_loaders:
        weight_decay = options.get("weight_decay", 1e-4)
        num_iter = len(data_loaders["train"])

        base_lr = options.get("fine_tune_lr", 1e-5)
        max_lr = options.get("fine_tune_max_lr", 5 * base_lr)

        optimizer = torch.optim.Adam(
            models_param,
            lr=base_lr,
            weight_decay=weight_decay,
        )

        cyc_scheduler = torch.optim.lr_scheduler.CyclicLR(
            optimizer,
            base_lr=base_lr,
            max_lr=max_lr,
            step_size_up=int(np.ceil(5 * num_iter)),
            mode="triangular",
            cycle_momentum=False,
        )

        print("Fine-tuning optimizer initialized.")
        print("base_lr:", base_lr)
        print("max_lr:", max_lr)
        print("weight_decay:", weight_decay)

    # --------------------------------------------------
    # Output directories
    # --------------------------------------------------
    m_state_dict_dir = None
    if "validation" in data_loaders:
        m_state_dict_dir = create_directory(
            os.path.join(wrk_dir, "model_statedict")
        )

    fig_dir = None
    if num_epochs > 1:
        fig_dir = create_directory(os.path.join(wrk_dir, "figures"))

    config_dir = create_directory(os.path.join(wrk_dir, "config"))

    ReaderWriter.dump_data(
        config,
        os.path.join(config_dir, "mconfig.pkl"),
    )

    ReaderWriter.dump_data(
        options,
        os.path.join(config_dir, "exp_options.pkl"),
    )

    mask_gen = MaskGenerator()

    # --------------------------------------------------
    # Train / validation loop
    # --------------------------------------------------
    for epoch in range(num_epochs):

        for dsettype in dsettypes:

            print(
                "device: {} | experiment_desc: {} | run_num: {} | "
                "epoch: {} | dsettype: {} | pid: {}".format(
                    device,
                    options.get("experiment_desc"),
                    run_num,
                    epoch,
                    dsettype,
                    pid,
                )
            )

            pred_score = []
            ref_score = []
            seqs_ids_lst = []

            data_loader = data_loaders[dsettype]
            epoch_loss = 0.0
            epoch_task_loss = 0.0
            epoch_distill_loss = 0.0

            requires_grad = dsettype == "train"

            for m, _ in models:
                if requires_grad:
                    m.train()
                else:
                    m.eval()

            if use_distillation:
                for tm, _ in teacher_models:
                    tm.eval()

            for samples_batch in tqdm(data_loader):

                with torch.set_grad_enabled(requires_grad):

                    y_hat_logit, y_batch, task_loss, b_seqs_id = (
                        forward_codonPrime_model(
                            samples_batch,
                            models_dict,
                            z_dim,
                            fdtype,
                            device,
                            loss_func,
                            outcome_indx,
                            seqfeat_only,
                            use_seqfeat,
                            mask_gen,
                            requires_grad,
                            log1ptransform=log1ptransform,
                        )
                    )

                    distill_loss = torch.tensor(
                        0.0,
                        dtype=fdtype,
                        device=device,
                    )

                    if use_distillation:
                        with torch.no_grad():
                            teacher_y_hat, _, _, _ = (
                                forward_codonPrime_model(
                                    samples_batch,
                                    teacher_models_dict,
                                    teacher_z_dim,
                                    fdtype,
                                    device,
                                    loss_func,
                                    outcome_indx,
                                    seqfeat_only,
                                    use_seqfeat,
                                    mask_gen,
                                    False,
                                    log1ptransform=log1ptransform,
                                )
                            )

                        distill_loss = distill_loss_func(
                            y_hat_logit,
                            teacher_y_hat.detach(),
                        )

                    if requires_grad:
                        loss = task_loss + distill_lambda * distill_loss

                        optimizer.zero_grad()
                        loss.backward()

                        torch.nn.utils.clip_grad_norm_(
                            models_param,
                            max_norm=options.get("grad_clip_norm", 1.0),
                        )

                        optimizer.step()

                        if cyc_scheduler is not None:
                            cyc_scheduler.step()
                    else:
                        loss = task_loss

                pred_score.extend(
                    torch.as_tensor(y_hat_logit)
                    .detach()
                    .cpu()
                    .tolist()
                )

                ref_score.extend(
                    torch.as_tensor(y_batch)
                    .detach()
                    .cpu()
                    .tolist()
                )

                seqs_ids_lst.extend(b_seqs_id)

                epoch_loss += loss.item()
                epoch_task_loss += task_loss.item()
                epoch_distill_loss += distill_loss.item()

            # --------------------------------------------------
            # Metrics
            # --------------------------------------------------
            epoch_avg_loss = epoch_loss / len(data_loader)
            epoch_avg_task_loss = epoch_task_loss / len(data_loader)
            epoch_avg_distill_loss = epoch_distill_loss / len(data_loader)

            epoch_loss_avgbatch[dsettype].append(epoch_avg_loss)

            pred_np = np.asarray(pred_score, dtype=np.float64)
            ref_np = np.asarray(ref_score, dtype=np.float64)

            if log1ptransform:
                pred_for_metrics = np.expm1(pred_np)
                ref_for_metrics = np.expm1(ref_np)
            else:
                pred_for_metrics = pred_np
                ref_for_metrics = ref_np

            modelscore = perfmetric_report_cont(
                pred_for_metrics.tolist(),
                ref_for_metrics.tolist(),
                epoch_avg_loss,
                epoch,
                flog_out[dsettype],
            )

            perf = modelscore.spearman_corr

            print("epoch_avg_loss:", epoch_avg_loss)
            print("epoch_avg_task_loss:", epoch_avg_task_loss)
            print("epoch_avg_distill_loss:", epoch_avg_distill_loss)
            print("modelscore.spearman_corr:", modelscore.spearman_corr)
            print("modelscore.pearson_corr:", modelscore.pearson_corr)

            # --------------------------------------------------
            # Save best model
            # --------------------------------------------------
            if perf > score_dict[dsettype].spearman_corr:

                score_dict[dsettype] = modelscore

                if dsettype == "validation" and m_state_dict_dir:
                    for m, m_name in models:
                        torch.save(
                            m.state_dict(),
                            os.path.join(
                                m_state_dict_dir,
                                f"{m_name}.pkl",
                            ),
                        )

                    ReaderWriter.dump_data(
                        {"epoch": epoch + 1},
                        os.path.join(
                            m_state_dict_dir,
                            "best_epoch.pkl",
                        ),
                    )

                if dsettype in {"validation", "test"}:
                    predictions_df = build_predictions_df(
                        seqs_ids_lst,
                        ref_for_metrics.tolist(),
                        pred_for_metrics.tolist(),
                        target_names,
                    )

                    predictions_df.to_csv(
                        os.path.join(
                            wrk_dir,
                            f"predictions_{dsettype}.csv",
                        )
                    )

    # --------------------------------------------------
    # Plot loss
    # --------------------------------------------------
    if num_epochs > 1 and fig_dir is not None:
        for dsettype in epoch_loss_avgbatch:
            plot_xy(
                np.arange(num_epochs),
                epoch_loss_avgbatch[dsettype],
                "number of epochs",
                f"{loss_type} loss",
                "epoch batch average loss",
                dsettype,
                fig_dir,
            )

    dump_dict_content(
        score_dict,
        list(score_dict.keys()),
        "score",
        wrk_dir,
    )
###@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
'''
PE-RNN model / pridict2.0 (Mathis et al., 2025)
'''
def build_pe_rnn_model(model_config, options, fdtype, device):
    models = []
    assemb_opt = options.get('assemb_opt')
    annot_embed = options.get('annot_embed')
    seqfeat_only = options.get('seqfeat_only')
    use_seqfeat = options.get('use_seqfeat')
    seqlevel_featdim = options.get('seqlevel_featdim')

    if seqfeat_only:
        use_seqfeat = True

    if not seqfeat_only:
        init_annot_embed = AnnotEmbeder_InitSeq(model_config.embed_dim, annot_embed, assemb_opt)
        mut_annot_embed = AnnotEmbeder_MutSeq(model_config.embed_dim, annot_embed, assemb_opt)

        if assemb_opt == 'stack':
            init_embed_dim = model_config.embed_dim + 3 * annot_embed
            mut_embed_dim = model_config.embed_dim + 2 * annot_embed
        else:
            init_embed_dim = mut_embed_dim = model_config.embed_dim

        z_dim = min(init_embed_dim, mut_embed_dim) // 2

        init_encoder = RNN_Net(init_embed_dim, model_config.embed_dim, z_dim, device,
                               model_config.num_hidden_layers, model_config.bidirection,
                               model_config.p_dropout, model_config.rnn_class,
                               model_config.nonlin_func, fdtype)

        mut_encoder = RNN_Net(mut_embed_dim, model_config.embed_dim, z_dim, device,
                              model_config.num_hidden_layers, model_config.bidirection,
                              model_config.p_dropout, model_config.rnn_class,
                              model_config.nonlin_func, fdtype)

        local_featemb_init_attn = FeatureEmbAttention(z_dim)
        local_featemb_mut_attn = FeatureEmbAttention(z_dim)
        global_featemb_init_attn = FeatureEmbAttention(z_dim)
        global_featemb_mut_attn = FeatureEmbAttention(z_dim)

        models += [
            (init_annot_embed, 'init_annot_embed'),
            (mut_annot_embed, 'mut_annot_embed'),
            (init_encoder, 'init_encoder'),
            (mut_encoder, 'mut_encoder'),
            (local_featemb_init_attn, 'local_featemb_init_attn'),
            (local_featemb_mut_attn, 'local_featemb_mut_attn'),
            (global_featemb_init_attn, 'global_featemb_init_attn'),
            (global_featemb_mut_attn, 'global_featemb_mut_attn')
        ]
    else:
        z_dim = model_config.embed_dim // 2

    if use_seqfeat:
        seqlevel_featembeder = MLPEmbedder(seqlevel_featdim, z_dim, 1,
                                           model_config.nonlin_func,
                                           model_config.p_dropout, 1)
        models.append((seqlevel_featembeder, 'seqlevel_featembeder'))

    decoder_input_dim = z_dim if seqfeat_only else (5 * z_dim if use_seqfeat else 4 * z_dim)
    decoder = MLPDecoder(decoder_input_dim, z_dim, 1, 2,
                         model_config.nonlin_func,
                         model_config.p_dropout, 1)
    models.append((decoder, 'decoder'))

    return models, z_dim


def forward_pe_rnn_model(
    samples_batch,
    models_dict,
    z_dim,
    fdtype,
    device,
    loss_func,
    outcome_indx,
    seqfeat_only,
    use_seqfeat,
    mask_gen,
    requires_grad,
    log1ptransform
):
    # Unpack batch
    (
        X_init_nucl, X_init_proto, X_init_pbs, X_init_rt,
        X_mut_nucl, X_mut_pbs, X_mut_rt,
        x_init_len, x_mut_len,
        seqlevel_feat, y_val, _, b_seqs_id
    ) = samples_batch

    # Prepare targets and sequence-level features
    y_batch_scaled = y_val.type(fdtype).to(device)
    y_batch_target = torch.log1p(y_batch_scaled[:, outcome_indx]) if log1ptransform else y_batch_scaled[:, outcome_indx]

    seqlevel_feat = seqlevel_feat.type(fdtype).to(device)

    # Compute input representation
    if seqfeat_only:
        model_input = models_dict['seqlevel_featembeder'](seqlevel_feat)

    else:
        # Annotated input embeddings
        X_init_batch = models_dict['init_annot_embed'](
            X_init_nucl.to(device),
            X_init_proto.to(device),
            X_init_pbs.to(device),
            X_init_rt.to(device)
        )
        X_mut_batch = models_dict['mut_annot_embed'](
            X_mut_nucl.to(device),
            X_mut_pbs.to(device),
            X_mut_rt.to(device)
        )

        # Attention masks for padded sequences
        x_init_m = mask_gen.create_content_mask(
            (X_init_batch.shape[0], X_init_batch.shape[1]),
            x_init_len
        )
        x_mut_m = mask_gen.create_content_mask(
            (X_mut_batch.shape[0], X_mut_batch.shape[1]),
            x_mut_len
        )

        # RNN encoders: contextual embeddings
        _, z_init = models_dict['init_encoder'].forward_complete(X_init_batch, x_init_len, requires_grad=requires_grad)
        _, z_mut = models_dict['mut_encoder'].forward_complete(X_mut_batch, x_mut_len, requires_grad=requires_grad)

        # Compute attention representations
        init_mask = x_init_m[:, :z_init.shape[1]].to(device)
        mut_mask = x_mut_m[:, :z_mut.shape[1]].to(device)

        # RTT annotations are not binary attention masks.
        rt_init_annot = X_init_rt[:, :z_init.shape[1]].to(device)
        rt_mut_annot = X_mut_rt[:, :z_mut.shape[1]].to(device)
        rt_init_mask = (
            ((rt_init_annot == 1) | (rt_init_annot == 2))
            & init_mask.bool()
        )
        rt_mut_mask = (
            ((rt_mut_annot == 1) | (rt_mut_annot == 2))
            & mut_mask.bool()
        )

        s_init_global, _ = models_dict['global_featemb_init_attn'](z_init, mask=init_mask)
        s_init_local, _ = models_dict['local_featemb_init_attn'](z_init, mask=rt_init_mask)
        s_mut_global, _ = models_dict['global_featemb_mut_attn'](z_mut, mask=mut_mask)
        s_mut_local, _ = models_dict['local_featemb_mut_attn'](z_mut, mask=rt_mut_mask)

        # Concatenate contextual representations
        model_input = torch.cat([
            s_init_global,
            s_init_local,
            s_mut_global,
            s_mut_local
        ], dim=-1)

        if use_seqfeat:
            seq_feat_emb = models_dict['seqlevel_featembeder'](seqlevel_feat)
            model_input = torch.cat([model_input, seq_feat_emb], dim=-1)

    # Decode predictions
    y_hat_logit = models_dict['decoder'](model_input).squeeze(-1)

    # Compute loss
    loss = loss_func(y_hat_logit, y_batch_target)

    return y_hat_logit, y_batch_target, loss, list(b_seqs_id)


def run_pe_RNN(data_partition, dsettypes, config, options, wrk_dir,
                              state_dict_dir=None, to_gpu=True, gpu_index=0,
                              use_seqfeat=True, seqfeat_only=False):
    import os
    import torch
    import numpy as np
    import torch.nn as nn
    from tqdm import tqdm

    if seqfeat_only:
        use_seqfeat = True

    pid = str(os.getpid())
    dataloader_config = config['dataloader_config']
    data_loaders, epoch_loss_avgbatch, score_dict, flog_out = construct_load_dataloaders(
        data_partition, dsettypes, dataloader_config, wrk_dir)

    device = get_device(to_gpu, gpu_index)
    fdtype = options['fdtype']
    loss_type = options.get('loss_func', 'mse')
    num_epochs = options.get('num_epochs', 50)
    run_num = options.get('run_num')
    model_config = config['model_config']
    model_name = options['model_name']
    target_names = options['target_names']
    target_outcome = options.get('target_outcome')
    outcome_indx = target_names.index(target_outcome)
    log1ptransform = options.get('log1ptransform', False)
    # Define loss
    loss_func_map = {
        'MSEloss': nn.MSELoss(reduction='mean'),
        'RMSEloss': nn.MSELoss(reduction='mean'),
        'L1loss': nn.L1Loss(reduction='mean'),
        'Huberloss': nn.SmoothL1Loss(reduction='mean'),
        'ScaledMSELoss': ScaledMSELoss()
    }
    loss_func = loss_func_map.get(loss_type, nn.MSELoss(reduction='mean'))

    # Build and initialize models
    models, z_dim = build_pe_rnn_model(model_config, options, fdtype, device)
    models_dict = {name: m for m, name in models}

    for m, _ in models:
        init_params_(m)

    if state_dict_dir:
        for m, name in models:
            m.load_state_dict(torch.load(
                os.path.join(state_dict_dir, f"{name}.pkl"),
                map_location=device,
                weights_only=True
            ))

    for m, _ in models:
        m.type(fdtype).to(device)

    # Optimizer and scheduler (only for training)
    if 'train' in data_loaders:
        num_iter = len(data_loaders['train'])
        models_param = [p for m, _ in models for p in m.parameters()]
        optimizer = torch.optim.Adam(models_param, weight_decay=options.get('weight_decay', 1e-4), lr=3e-4)
        cyc_scheduler = torch.optim.lr_scheduler.CyclicLR(
            optimizer, base_lr=3e-4, max_lr=1.5e-3,
            step_size_up=int(np.ceil(5 * num_iter)),
            mode='triangular', cycle_momentum=False
        )

    # Directories and logging
    m_state_dict_dir = create_directory(os.path.join(wrk_dir, 'model_statedict')) if 'validation' in data_loaders else None
    fig_dir = create_directory(os.path.join(wrk_dir, 'figures')) if num_epochs > 1 else None
    config_dir = create_directory(os.path.join(wrk_dir, 'config'))
    ReaderWriter.dump_data(config, os.path.join(config_dir, 'mconfig.pkl'))
    ReaderWriter.dump_data(options, os.path.join(config_dir, 'exp_options.pkl'))

    mask_gen = MaskGenerator()
    print("Training initialized.")

    for epoch in range(num_epochs):
        for dsettype in dsettypes:
            print(f"Epoch {epoch} | Dataset: {dsettype}")
            pred_score, ref_score, seqs_ids_lst = [], [], []
            data_loader = data_loaders[dsettype]
            epoch_loss = 0.
            requires_grad = (dsettype == 'train')

            # Switch model mode
            for m, _ in models:
                m.train() if requires_grad else m.eval()

            for samples_batch in tqdm(data_loader):
                y_hat_logit, y_batch, loss, b_seqs_id = forward_pe_rnn_model(
                    samples_batch, models_dict, z_dim, fdtype, device,
                    loss_func, outcome_indx, seqfeat_only, use_seqfeat,
                    mask_gen, requires_grad, log1ptransform=log1ptransform
                )

                if requires_grad:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    cyc_scheduler.step()

                pred_score.extend(y_hat_logit.tolist())
                ref_score.extend(y_batch.tolist())
                seqs_ids_lst.extend(b_seqs_id)
                epoch_loss += loss.item()

            epoch_loss_avgbatch[dsettype].append(epoch_loss / len(data_loader))
            modelscore = perfmetric_report_cont(
                pred_score, ref_score,
                epoch_loss_avgbatch[dsettype][-1],
                epoch, flog_out[dsettype]
            )
            perf = modelscore.pearson_corr   #spearman_corr   

            # Save best model
            if perf > score_dict[dsettype].pearson_corr:
                score_dict[dsettype] = modelscore
                if dsettype == 'validation' and m_state_dict_dir:
                    for m, m_name in models:
                        torch.save(m.state_dict(), os.path.join(m_state_dict_dir, f'{m_name}.pkl'))
                    ReaderWriter.dump_data({'epoch': epoch + 1}, os.path.join(m_state_dict_dir, 'best_epoch.pkl'))

                if dsettype in {'test', 'validation'}:
                    predictions_df = build_predictions_df(seqs_ids_lst, ref_score, pred_score, target_names)
                    predictions_df.to_csv(os.path.join(wrk_dir, f'predictions_{dsettype}.csv'))

    # Plot training curves
    if num_epochs > 1:
        for dsettype in epoch_loss_avgbatch:
            plot_xy(
                np.arange(num_epochs),
                epoch_loss_avgbatch[dsettype],
                'number of epochs', f'{loss_type} loss',
                'epoch batch average loss',
                dsettype, fig_dir
            )

    dump_dict_content(score_dict, list(score_dict.keys()), 'score', wrk_dir)

def train_val_run_PE_RNN(datatensor_partitions, config_map, train_val_dir, run_gpu_map, statedict_dir=None, num_epochs=20, use_seqfeat=True, seqfeat_only=False):
    dsettypes = ['train', 'validation']
    mconfig, options = config_map
    options['num_epochs'] = num_epochs  # override number of epochs using user specified value
    options['train_flag'] = True
    options['use_seqfeat'] = use_seqfeat
    options['seqfeat_only'] = seqfeat_only


    for run_num in datatensor_partitions:
        # update options run num to the current run
        options['run_num'] = run_num
        data_partition = datatensor_partitions[run_num]
        # tr_val_dir = create_directory(train_val_dir)
        path = os.path.join(train_val_dir, 'train_val', 'run_{}'.format(run_num))
        wrk_dir = create_directory(path)
        # print(wrk_dir)
        config_num = os.path.basename(train_val_dir)
        print(f'config_{config_num}')

        
        if statedict_dir is not None:
            state_dict_pth = os.path.join(statedict_dir, 
                                          'train_val', 
                                          'run_{}'.format(run_num),
                                          'model_statedict')
            
            print('state_dict_pth:', state_dict_pth)

        if options.get('model_name') == 'PE_RNN':
            run_pe_RNN(data_partition, 
                               dsettypes, 
                               mconfig, 
                               options, 
                               wrk_dir,
                               state_dict_dir=None,
                               to_gpu=True, 
                               gpu_index=run_gpu_map[run_num],
                               use_seqfeat=use_seqfeat,
                               seqfeat_only=seqfeat_only)



def test_run_PE_RNN(datatensor_partitions, config_map, train_val_dir, test_dir, run_gpu_map, num_epochs=1, use_seqfeat=True, seqfeat_only=False):
    dsettypes = ['test']
    mconfig, options = config_map
    options['num_epochs'] = num_epochs  # override number of epochs using user specified value
    options['train_flag'] = False
    options['use_seqfeat'] = use_seqfeat
    options['seqfeat_only'] = seqfeat_only

    for run_num in datatensor_partitions:
        # update options fold num to the current fold
        options['run_num'] = run_num
        data_partition = datatensor_partitions[run_num]
        train_dir = create_directory(os.path.join(train_val_dir, 'train_val', 'run_{}'.format(run_num)))
        if os.path.exists(train_dir):
            # load state_dict pth
            state_dict_pth = os.path.join(train_dir, 'model_statedict')
            path = os.path.join(test_dir, 'test', 'run_{}'.format(run_num))
            test_wrk_dir = create_directory(path)

                
            if options.get('model_name') == 'PE_RNN':
                run_pe_RNN(data_partition, 
                                   dsettypes, 
                                   mconfig, 
                                   options, 
                                   test_wrk_dir,
                                   state_dict_dir=state_dict_pth, 
                                   to_gpu=True, 
                                   gpu_index=run_gpu_map[run_num],
                                        use_seqfeat=use_seqfeat,
                                        seqfeat_only=seqfeat_only)
                            
        else:
            print('WARNING: train dir not found: {}'.format(path))



