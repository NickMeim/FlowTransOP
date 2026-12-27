"""Directional flow refit using the study's frozen autoencoders."""
import numpy as np
import torch
from transact_utility_gpu import transact_align_gpu

print2log = print


def getSamples(N, batchSize):
    order = np.random.permutation(N)
    outList = []
    while len(order) > 0:
        outList.append(order[:batchSize])
        order = order[batchSize:]
    if len(outList[-1]) < batchSize:
        outList[-1] = np.append(outList[-1], np.random.permutation(N)[0:(batchSize - len(outList[-1]))])
    return outList


def train_RNAseq_flowMatch_fold(model_params, device, x_1_train, x_2_train,z_1_train,z_2_train,flow,
                    bs_1:int, bs_2:int, NUM_EPOCHS:int,
                    translation_direction = '1 to 2',
                    plot_label: str = ''):
    import os
    from matplotlib import pyplot as plt

    # Combine parameters and create optimizers/schedulers
    allParams = list(flow.parameters())
    optimizer = torch.optim.Adam(allParams, lr=model_params['encoding_lr'], weight_decay=0)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                step_size=model_params['schedule_step_enc'],
                                                gamma=model_params['gamma_enc'])
    flow_loss_fn = torch.nn.MSELoss()

    # Get dataset sizes
    N_1 = x_1_train.shape[0]
    N_2 = x_2_train.shape[0]

    # Per-epoch trackers (mean and std across batches)
    epoch_loss_mean      = []
    epoch_loss_std       = []
    epoch_flow_loss_mean = []
    epoch_flow_loss_std  = []
    epoch_dist_loss_mean = []
    epoch_dist_loss_std  = []

    # Training loop
    progress = model_params.get("_progress")
    first_epoch = progress.restore(flow, optimizer, scheduler) if progress else 0
    for e in range(first_epoch, NUM_EPOCHS):
        flow.train()
        import hashlib
        sample_hash = hashlib.sha256()
        effective, mass = [], []
        # Generate training batches
        trainloader_1 = getSamples(N_1, bs_1)
        trainloader_2 = getSamples(N_2, bs_2)
        maxLen = max(len(trainloader_1), len(trainloader_2))
        # Pad shorter trainloader if needed
        if len(trainloader_1) < maxLen:
            while len(trainloader_1) < maxLen:
                trainloader_1 += getSamples(N_1, bs_1)[:maxLen - len(trainloader_1)]
        if len(trainloader_2) < maxLen:
            while len(trainloader_2) < maxLen:
                trainloader_2 += getSamples(N_2, bs_2)[:maxLen - len(trainloader_2)]
        # Iterate through batches
        batch_losses = []
        batch_flow_losses = []
        batch_dist_losses = []
        for j in range(maxLen):
            dataIndex_1 = trainloader_1[j]
            dataIndex_2 = trainloader_2[j]
            # Get data for the batch
            X_1 = x_1_train[dataIndex_1, :]#.cpu().numpy()#.double().to(device)
            X_2 = x_2_train[dataIndex_2, :]#.cpu().numpy()#.double().to(device)
            z_1 = z_1_train[dataIndex_1, :]#.double().to(device)
            z_2 = z_2_train[dataIndex_2, :]#.double().to(device)
            X_2_aligned, X_1_aligned, _,_ = transact_align_gpu(
                X_2,        # source → will become Z_source
                X_1,        # target → will become Z_target
                n_src_pcs=75,
                n_tgt_pcs=75,
                n_pv=30,
                kernel='rbf',
                gamma=model_params["_kernel_gamma"]
            )
            X_1_aligned = X_1_aligned  - X_1_aligned.mean(0)
            X_2_aligned = X_2_aligned  - X_2_aligned.mean(0)
            C = X_1_aligned @ X_2_aligned.T
            # Using z_1 and z_2 as the latent representations for flow matching
            # Then in each iteration:
            C = C/C.max()
            sample_hash.update(np.asarray(dataIndex_1,dtype="<i8").tobytes())
            sample_hash.update(np.asarray(dataIndex_2,dtype="<i8").tobytes())
            if j < 3:
                w = C.detach().relu()
                effective.append(float(w.mean().square()/w.square().mean()))
                mass.append(float(w.mean()))
                del w
            optimizer.zero_grad()
            if translation_direction == '1 to 2':
                # Translate z1 to z2 with flow
                if z_1.shape[0] == z_2.shape[0]:
                    t = torch.rand(len(z_1), 1).float().to(device)
                    z_t = (1 - t) * z_1 + t * z_2
                    dz_t = z_2 - z_1
                elif z_1.shape[0] > z_2.shape[0]:
                    t = torch.rand(len(z_2), 1).float().to(device)
                    z_t = (1 - t) * z_1[:z_2.shape[0]] + t * z_2
                    dz_t = z_2 - z_1[:z_2.shape[0]]
                else:
                    t = torch.rand(len(z_1), 1).float().to(device)
                    z_t = (1 - t) * z_1 + t * z_2[:z_1.shape[0]]
                    dz_t = z_2[:z_1.shape[0]] - z_1
                flow_loss = flow_loss_fn(flow(z_t, t), dz_t)
                ## Conditioned based on initial correlation
                n_steps = 10
                time_steps = torch.linspace(0, 1.0, n_steps + 1, device=device, dtype=torch.float)
                z12 = z_1.clone()
                for step in range(n_steps):
                    z12 = flow.step(z12, time_steps[step], time_steps[step + 1])
                dist = torch.cdist(z12, z_2) * torch.nn.functional.relu(C)
                dist = torch.sum(dist)
            else:
                # Translate now z2 to z1
                if z_1.shape[0] == z_2.shape[0]:
                    t = torch.rand(len(z_2), 1).float().to(device)
                    z_t = (1 - t) * z_2 + t * z_1
                    dz_t = z_1 - z_2
                elif z_2.shape[0] > z_1.shape[0]:
                    t = torch.rand(len(z_1), 1).float().to(device)
                    z_t = (1 - t) * z_2[:z_1.shape[0]] + t * z_1
                    dz_t = z_1 - z_2[:z_1.shape[0]]
                else:
                    t = torch.rand(len(z_2), 1).float().to(device)
                    z_t = (1 - t) * z_2 + t * z_1[:z_2.shape[0]]
                    dz_t = z_1[:z_2.shape[0]] - z_2
                flow_loss = flow_loss_fn(flow(z_t, t), dz_t)
                ## Conditioned based on initial correlation
                n_steps = 10
                time_steps = torch.linspace(0, 1.0, n_steps + 1, device=device, dtype=torch.float)
                z21 = z_2.clone()
                for step in range(n_steps):
                    z21 = flow.step(z21, time_steps[step], time_steps[step + 1])
                dist = torch.cdist(z_1, z21) * torch.nn.functional.relu(C)
                dist = torch.sum(dist)
            loss = model_params['flow_lambda'] * flow_loss + model_params['conditional_flow_lambda']*dist
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss epoch {e+1} batch {j}")
            loss.backward(retain_graph=True)
            optimizer.step()

            batch_losses.append(loss.item())
            batch_flow_losses.append(flow_loss.item())
            batch_dist_losses.append(dist.item())

        scheduler.step()
        epoch_loss_mean.append(np.nanmean(batch_losses))
        epoch_loss_std.append(np.nanstd(batch_losses))
        epoch_flow_loss_mean.append(np.nanmean(batch_flow_losses))
        epoch_flow_loss_std.append(np.nanstd(batch_flow_losses))
        epoch_dist_loss_mean.append(np.nanmean(batch_dist_losses))
        epoch_dist_loss_std.append(np.nanstd(batch_dist_losses))

        outString = 'Epoch={:.0f}/{:.0f}'.format(e+1,NUM_EPOCHS)
        outString += ', distance loss={:.4f}'.format(epoch_dist_loss_mean[-1])
        outString += ', flow loss={:.4f}'.format(epoch_flow_loss_mean[-1])
        outString += ', loss={:.4f}'.format(epoch_loss_mean[-1])
        print2log(outString)

        if progress:
            if not np.isfinite(batch_losses).all():
                raise ValueError(f"Nonfinite training loss at epoch {e+1}")
            progress.save(e+1, flow, optimizer, scheduler, dict(epoch=e+1, batches=maxLen,
                order_hash=sample_hash.hexdigest(), effective_fraction=float(np.mean(effective)),
                mean_weight=float(np.mean(mass)), flow_loss=float(epoch_flow_loss_mean[-1]),
                structural_loss=float(epoch_dist_loss_mean[-1]), total_loss=float(epoch_loss_mean[-1]),
                weighted_ratio=float(model_params['conditional_flow_lambda']*epoch_dist_loss_mean[-1]/
                    (model_params['flow_lambda']*epoch_flow_loss_mean[-1]))))

    if progress:
        return None, flow.eval()

    # Save training curves figure
    os.makedirs('training_plots', exist_ok=True)
    safe_dir = translation_direction.replace(' ', '_')
    fname_tag = f'_{plot_label}' if plot_label else ''
    epochs = np.arange(1, NUM_EPOCHS + 1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    def _fill(ax, mean, std, title, color):
        mean, std = np.array(mean), np.array(std)
        ax.plot(epochs, mean, color=color)
        ax.fill_between(epochs, mean - std, mean + std, alpha=0.3, color=color)
        ax.set_title(title); ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')

    _fill(axes[0], epoch_loss_mean,      epoch_loss_std,      'Total Loss',    'steelblue')
    _fill(axes[1], epoch_flow_loss_mean, epoch_flow_loss_std, 'Flow Loss',     'darkorange')
    _fill(axes[2], epoch_dist_loss_mean, epoch_dist_loss_std, 'Distance Loss', 'seagreen')
    plt.suptitle(f'Flow training — direction: {translation_direction}', fontsize=13)
    plt.tight_layout()
    fig_path = os.path.join('training_plots', f'flow_{safe_dir}{fname_tag}.png')
    fig.savefig(fig_path, dpi=150); plt.close(fig)
    print2log(f'Training plot saved to {os.path.abspath(fig_path)}')

    flow.eval()
    with torch.no_grad():
        if translation_direction == '1 to 2':
            n_steps = 10
            time_steps = torch.linspace(0, 1.0, n_steps + 1, device=device, dtype=torch.float)
            ztran = z_1_train.clone()
            for step in range(n_steps):
                ztran = flow.step(ztran, time_steps[step], time_steps[step + 1])
        else:
            n_steps = 10
            time_steps = torch.linspace(0, 1.0, n_steps + 1, device=device, dtype=torch.float)
            ztran = z_2_train.clone()
            for step in range(n_steps):
                ztran = flow.step(ztran, time_steps[step], time_steps[step + 1])
    return (ztran,flow)
