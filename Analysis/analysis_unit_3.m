%% Analysis script for Monkey EEG dataset
% This script loads the merged classification data, extracts trial
% segments for various analyses (up vs down classification, rest vs force
% classification, power around threshold change), performs feature
% extraction, classification, and regression, and summarises the
% results.  All helper functions are defined at the end of the file.

%% Configuration
close all;clear; clc;

% Location of the merged dataset produced by Mixall_3.  Update these
% paths to match your environment.  The MAT file is expected to
% contain either a top‑level struct named Manooch/Feri or a struct
% named dataStruct with fields Manooch/Feri.
trialDir = 'D:\IUST\Article\Monkey Lab\Data Analysis\Data';
mergedFile = 'Classification_data9.mat';
fs = 1000;                        % sampling frequency (Hz)

% Flags to enable specific analyses
enable_up_down_classification    = true;
enable_rest_force_classification = true;
enable_threshold_power_analysis  = true;
% Additional analyses flag (alpha/beta ERSP and delta‑gamma coupling)
enable_additional_analyses       = true;

%% Load merged data
fprintf('Loading merged data from %s...\n', mergedFile);
fullPath = fullfile(trialDir, mergedFile);
tmp = load(fullPath);
% Determine which monkey struct is present (Manooch or Feri).  The
% dataset may wrap the monkey struct in a dataStruct field.  Use a
% case‑insensitive search for field names containing ``manooch`` or
% ``feri``.
if isfield(tmp,'dataStruct') && isstruct(tmp.dataStruct)
    ds = tmp.dataStruct;
    mdata = [];
    fn = fieldnames(ds);
    for k = 1:numel(fn)
        if contains(lower(fn{k}),'manooch') || contains(lower(fn{k}),'feri')
            mdata = ds.(fn{k});
            break
        end
    end
    if isempty(mdata)
        error('analysis_unit:InvalidData','No Manooch/Feri struct found in dataStruct.');
    end
else
    if isfield(tmp,'Manooch')
        mdata = tmp.Manooch;
    elseif isfield(tmp,'manooch')
        mdata = tmp.manooch;
    elseif isfield(tmp,'Feri')
        mdata = tmp.Feri;
    elseif isfield(tmp,'feri')
        mdata = tmp.feri;
    else
        error('analysis_unit:InvalidData','No Manooch/Feri struct found.');
    end
end

% Extract key EEG and force segments
downTrials      = mdata.downEEG.Cuetoend_SIG;
upTrials        = mdata.upEEG.Cuetoend_SIG;
downForceTrials = mdata.downForce.Cuetoend_SIG;
upForceTrials   = mdata.upForce.Cuetoend_SIG;

% Whole trial signals and timing information (for rest/force segmentation)
downWhole  = mdata.downEEG.Whole_SIG;
upWhole    = mdata.upEEG.Whole_SIG;
downWholeForceTrials = mdata.downForce.Whole_SIG;
upWholeForceTrials   = mdata.upForce.Whole_SIG;
downTiming = mdata.downForce.Timing;
upTiming   = mdata.upForce.Timing;

%% Additional analyses (event‑related power and delta–gamma coupling)
if enable_additional_analyses
    fprintf('Running additional analyses (alpha/beta power and delta–gamma coupling)...\n');
    [alphaPower, betaPower, MI] = additional_analyses(upTrials, downTrials, fs);
    % Plot event‑related power curves and modulation index
    figure('Name','Event‑related power and modulation index');
    t = linspace(0,1,size(alphaPower,2));
    subplot(3,1,1);
    plot(t, alphaPower(1,:),'b','LineWidth',1.5); hold on;
    plot(t, alphaPower(2,:),'r','LineWidth',1.5);
    title('Alpha (8–12 Hz) event‑related power'); xlabel('Normalised time'); ylabel('Rel. power (dB)'); legend('Down','Up'); grid on;
    subplot(3,1,2);
    plot(t, betaPower(1,:),'b','LineWidth',1.5); hold on;
    plot(t, betaPower(2,:),'r','LineWidth',1.5);
    title('Beta (15–30 Hz) event‑related power'); xlabel('Normalised time'); ylabel('Rel. power (dB)'); legend('Down','Up'); grid on;
    % Compute modulation index means separately for down and up trials
    nDown = numel(downTrials);
    meanMIDown = mean(MI(1,1:nDown));
    meanMIUp   = mean(MI(2,nDown+1:end));
    subplot(3,1,3);
    bar([meanMIDown, meanMIUp]); set(gca,'XTickLabel',{'Down','Up'});
    ylabel('Modulation index'); title('Delta–gamma coupling'); grid on;
end

%% Up vs down classification
if enable_up_down_classification
    fprintf('\nPerforming up vs down classification...\n');
    [DataUD, LabelsUD] = build_dataset(upTrials, downTrials, fs);
    numFeat = 20;
    [cvAccUD, aucValsUD, featOrderUD, chanceAccUD] = classify_trials(DataUD, LabelsUD, numFeat);
    fprintf('  Mean accuracy (5×10‑fold CV): %.2f%%\n', mean(cvAccUD)*100);
    fprintf('  Best feature AUC: %.3f\n', max(aucValsUD));
    fprintf('  Mean chance‑level accuracy: %.2f%%\n', mean(chanceAccUD)*100);
end

%% Rest vs force classification
if enable_rest_force_classification
    fprintf('\nExtracting rest and force segments for classification...\n');
    % Down trials
    [restD, forceD] = extract_rest_force_segments(downWhole, downTiming, fs);
    % Up trials
    [restU, forceU] = extract_rest_force_segments(upWhole, upTiming, fs);
    % Concatenate
    restSegs  = [restD, restU];
    forceSegs = [forceD, forceU];
    fprintf('Performing rest vs force classification...\n');
    [DataRF, LabelsRF] = build_dataset(forceSegs, restSegs, fs);
    [cvAccRF, aucValsRF, featOrderRF, chanceAccRF] = classify_trials(DataRF, LabelsRF, numFeat);
    fprintf('  Mean accuracy (5×10‑fold CV): %.2f%%\n', mean(cvAccRF)*100);
    fprintf('  Best feature AUC: %.3f\n', max(aucValsRF));
    fprintf('  Mean chance‑level accuracy: %.2f%%\n', mean(chanceAccRF)*100);
end

%% Regression analysis
fprintf('\nRunning regression analysis (force prediction)...\n');

[SIG, Force, info] = make_trials_SIG_Force(mdata, ...
    'SegmentField','Cuetoend_SIG', ...
    'EEGChannels',[4 5 6], ...
    'FallbackNch',3, ...
    'ForceCol',2, ...
    'InterpMethod','linear', ...
    'ExtrapVal','extrap', ...
    'Verbose',true);

F = feat_extraction(SIG, Force, 'sp_filter',"off", 'Fs',fs, 'remove_channels',"on");

opts = struct('METHOD','LS','FS_type','corr','K',5,'FeatStep',5,'OutputSmoothing','y','SaveResults','n');
Reg = regression_ordinary(F.features_1,F.final_target_1,opts);

plot_trials_overview(SIG, Force, [1 2 3]);

plot_regression_summary(Reg, sprintf('sub %s — %s', Reg.reg_results_avg.sub_no, Reg.reg_results_avg.Method));

%% Threshold change power analysis
if enable_threshold_power_analysis
    fprintf('\nComputing power before and after threshold change...\n');
    [prePower, postPower, bandNames] = threshold_power_analysis(downTrials, upTrials, downTiming, upTiming, fs);
    % Plot bar charts for each frequency band
    figure('Name','Threshold change power analysis');
    nBands = numel(bandNames);
    for b = 1:nBands
        subplot(nBands,1,b);
        bar([prePower(1,b), prePower(2,b); postPower(1,b), postPower(2,b)]);
        set(gca,'XTickLabel',{'Pre','Post'});
        ylabel(sprintf('Power (%s)', bandNames{b}));
        title(sprintf('%s band power before vs after threshold change', bandNames{b}));
        legend({'Down','Up'});
        grid on;
    end
end

%% Summary of expected results from manuscript
fprintf(['\nSummary of expected results (from manuscript):\n' ...
    '  Classification accuracy (High vs Low force):   63%%\n' ...
    '  Classification accuracy (Rest vs Force):       80%%\n' ...
    '  Regression correlation coefficient:            0.35\n']);

%% -------------------------------------------------------------------------
%% Helper functions

function [alphaPower, betaPower, MI] = additional_analyses(upTrials, downTrials, fs)
% Compute average alpha/beta power envelopes and delta–gamma coupling.
% upTrials and downTrials are cell arrays containing EEG segments (n×m).
trials = {downTrials{:}, upTrials{:}};
labels = [zeros(1,numel(downTrials)), ones(1,numel(upTrials))];
nTrials = numel(trials);
% Determine minimum length across trials
minLen = inf;
for i = 1:nTrials
    if ~isempty(trials{i})
        minLen = min(minLen, size(trials{i},1));
    end
end
alphaPower = zeros(2, minLen);
betaPower  = zeros(2, minLen);
MI_vals    = zeros(2, nTrials);
% Design filters
[bA,aA] = butter(4,[8 12]/(fs/2),'bandpass');
[bB,aB] = butter(4,[15 30]/(fs/2),'bandpass');
[bD,aD] = butter(4,[2 4]/(fs/2),'bandpass');
[bG,aG] = butter(4,[30 45]/(fs/2),'bandpass');
for i = 1:nTrials
    if isempty(trials{i})
        continue
    end
    x = mean(trials{i}(:,1:min(3,size(trials{i},2))),2);
    % Alpha and beta power envelopes
    xa = filtfilt(bA,aA,x); xb = filtfilt(bB,aB,x);
    pa = abs(hilbert(xa)).^2; pb = abs(hilbert(xb)).^2;
    pa = interp1(linspace(0,1,numel(pa)), pa, linspace(0,1,minLen));
    pb = interp1(linspace(0,1,numel(pb)), pb, linspace(0,1,minLen));
    base = 1:round(0.1*minLen);
    pa = 10*log10(pa ./ mean(pa(base)));
    pb = 10*log10(pb ./ mean(pb(base)));
    alphaPower(labels(i)+1,:) = alphaPower(labels(i)+1,:) + pa;
    betaPower(labels(i)+1,:)  = betaPower(labels(i)+1,:)  + pb;
    % Delta–gamma phase–amplitude coupling
    xd = filtfilt(bD,aD,x);
    xg = filtfilt(bG,aG,x);
    phaseD = angle(hilbert(xd));
    ampG   = abs(hilbert(xg));
    nBins = 18;
    edges = linspace(-pi,pi,nBins+1);
    ampMean = zeros(1,nBins);
    for b = 1:nBins
        idx = phaseD >= edges(b) & phaseD < edges(b+1);
        ampMean(b) = mean(ampG(idx));
    end
    ampMean = ampMean / sum(ampMean + eps);
    MI_vals(labels(i)+1,i) = (log(nBins) + sum(ampMean .* log(ampMean + eps))) / log(nBins);
end
% Normalise by number of trials per class
for c = 1:2
    nC = sum(labels == (c-1));
    alphaPower(c,:) = alphaPower(c,:) / max(nC,1);
    betaPower(c,:)  = betaPower(c,:)  / max(nC,1);
end
MI = MI_vals;
end

function [restSegs, forceSegs] = extract_rest_force_segments(wholeTrials, timingCells, fs)
% Extract rest and force EEG segments from entire trials using timing
% information.  Rest spans from trial start to go cue; force spans
% from go cue to trial end.  Only EEG channels are returned.
restSegs = {};
forceSegs = {};
nTrials = numel(wholeTrials);
for i = 1:nTrials
    trial = wholeTrials{i};
    times = timingCells{i};
    if isempty(trial) || isempty(times)
        continue
    end
    % times: [trial_start, go_cue, r1_pass, first_reward, trial_end, r2_pass, flag, thresh_change]
    tStart = times(1);
    tGo    = times(2);
    tEnd   = times(5);
    restLenSamples  = max(round((tGo - tStart) * fs), 1);
    nSamp = size(trial,1);
    restEnd = min(restLenSamples, nSamp);
    forceStart = restEnd + 1;
    if forceStart > nSamp
        continue
    end
    % Select EEG channels: use columns 4:6 if available, else first three
    if size(trial,2) >= 6
        eegData = trial(:,4:6);
    elseif size(trial,2) >= 3
        eegData = trial(:,1:3);
    else
        eegData = trial;
    end
    restSegs{end+1}  = eegData(1:restEnd, :);
    forceSegs{end+1} = eegData(forceStart:end, :);
end
end

function [Data, Labels] = build_dataset(upTrials, downTrials, fs)
% Construct a feature matrix and label vector from two sets of trials.
trials = {downTrials{:}, upTrials{:}};
Labels = [zeros(1,numel(downTrials)), ones(1,numel(upTrials))]';
nTrials = numel(trials);
Data = zeros(nTrials, 75);
for i = 1:nTrials
    if isempty(trials{i})
        continue
    end
    Data(i,:) = extract_features(trials{i}, fs);
end
end

function [cvAccr, aucVals, featOrder, chanceAccr] = classify_trials(Data, Labels, numFeat)
% Perform feature ranking and SVM classification with chance baseline.
nFeat = size(Data,2);
aucVals = zeros(nFeat,1);
for f = 1:nFeat
    try
        [~,~,~,aucVals(f)] = perfcurve(Labels, Data(:,f), 1);
    catch
        aucVals(f) = 0;
    end
end
[~, featOrder] = sort(aucVals,'descend');
selected = featOrder(1:min(numFeat,nFeat));
X = Data(:,selected);
Y = Labels;
cvAcc = zeros(5,1);
chanceAcc = zeros(5,1);
cvp = cvpartition(Y,'KFold',10);
for rep = 1:5
    preds = zeros(size(Y));
    predsChance = zeros(size(Y));
    Yshuf = Y(randperm(length(Y)));
    for fold = 1:cvp.NumTestSets
        trIdx = cvp.training(fold);
        teIdx = cvp.test(fold);
        % Train on true labels
        mdl = fitcsvm(X(trIdx,:), Y(trIdx), 'KernelFunction','linear','Standardize',1);
        preds_Labels = predict(mdl, X(teIdx,:));
        cvAcc =(sum(preds_Labels==Y(teIdx))/numel(preds_Labels));
        % Train on shuffled labels for chance baseline
        mdlChance = fitcsvm(X(trIdx,:), Yshuf(trIdx), 'KernelFunction','linear','Standardize',1);
        predsChance_Labels = predict(mdlChance, X(teIdx,:));
        cvAcc_Chance =(sum(predsChance_Labels==Yshuf(teIdx))/numel(predsChance_Labels));
    end
    cvAccr(rep) = mean(cvAcc);
    chanceAccr(rep) = mean(cvAcc_Chance);
end
end

function feats = extract_features(trial, fs)
% Compute 75 features (entropy, Hjorth parameters, kurtosis) across
% five frequency bands for up to three EEG channels.
if isempty(trial)
    feats = zeros(1,75);
    return
end
bands = {[0.5 40],[4 8],[8 14],[14 30],[30 45]};
nBands = numel(bands);
nCh = min(3,size(trial,2));
feats = zeros(nBands,5,nCh);
for b = 1:nBands
    [bf,af] = butter(4,bands{b}/(fs/2),'bandpass');
    for ch = 1+3:nCh+3
        x = filtfilt(bf,af, trial(:,ch-3));
        x = zscore(x);
        feats(b,1,ch-3) = shannon_entropy(x);
        [act,mob,comp] = hjorth_params(x);
        feats(b,2,ch-3) = act;
        feats(b,3,ch-3) = mob;
        feats(b,4,ch-3) = comp;
        feats(b,5,ch-3) = kurtosis(x);
    end
end
feats = feats(:)';
end

function [activity,mobility,complexity] = hjorth_params(sig)
sig = sig(:);
d1 = diff(sig);
d2 = diff(d1);
v0 = var(sig);
v1 = var(d1);
v2 = var(d2);
activity   = v0;
mobility   = sqrt(v1/(v0 + eps));
complexity = sqrt((v2/(v1 + eps))/(v1/(v0 + eps) + eps));
end

function ent = shannon_entropy(sig)
sig = sig(:) - mean(sig);
edges = linspace(min(sig), max(sig), 51);
p = histcounts(sig, edges, 'Normalization','probability');
p = p(p>0);
ent = -sum(p .* log2(p));
end

function [prePower, postPower, bandNames] = threshold_power_analysis(downTrials, upTrials, downTiming, upTiming, fs)
% Compute average band power before and after the threshold change for
% down and up conditions.  Pre‑threshold segment spans from go cue to
% threshold change; post‑threshold segment spans from threshold change
% to trial end.  Returns 2×nBands matrices of mean power.
bandList = {[4 8],[8 14],[14 30],[30 45]};
bandNames = {'Theta','Alpha','Beta','Gamma'};
nBands = numel(bandList);
% Down trials
[preDown, postDown] = compute_power_segments(downTrials, downTiming, bandList, fs);
% Up trials
[preUp, postUp] = compute_power_segments(upTrials, upTiming, bandList, fs);
prePower  = [preDown; preUp];
postPower = [postDown; postUp];
end

function [preAvg, postAvg] = compute_power_segments(trials, timingCells, bandList, fs)
% Helper to compute mean power in specified bands for pre‑ and
% post‑threshold segments across all trials.  Pre segment: go cue to
% threshold change; post segment: threshold change to trial end.  The
% EEG trials are assumed to start at the go cue.
nBands = numel(bandList);
preVals  = zeros(0, nBands);
postVals = zeros(0, nBands);
for i = 1:numel(trials)
    trial = trials{i};
    times = timingCells{i};
    if isempty(trial) || isempty(times)
        continue
    end
    % times: [trial_start, go_cue, r1_pass, first_reward, trial_end, r2_pass, flag, thresh_change]
    tStart    = times(1);
    tThresh = times(end);
    tEnd   = times(5);
    Thr_Time=(tThresh-tStart)*fs;
    % Convert to lengths relative to go cue (trial starts at go cue)
    nSamp = size(trial,1);
    try
        preSeg  = trial(round(Thr_Time-0.3*fs:Thr_Time), :);
        postSeg = trial(round(Thr_Time+1:Thr_Time+1+0.3*fs), :);
        preBand  = zeros(1,nBands);
        postBand = zeros(1,nBands);
        for b = 1:nBands
            [bf,af] = butter(4, bandList{b}/(fs/2), 'bandpass');
            % Use the first three channels if available
            xPre  = mean(preSeg(:,1+3:min(3,size(preSeg,2))+3),2);
            xPost = mean(postSeg(:,1+3:min(3,size(postSeg,2))+3),2);
            xPreFilt  = filtfilt(bf,af,xPre);
            xPostFilt = filtfilt(bf,af,xPost);
            preBand(b)  = mean(abs(hilbert(xPreFilt)).^2);
            postBand(b) = mean(abs(hilbert(xPostFilt)).^2);
        end
        preVals  = [preVals; preBand];
        postVals = [postVals; postBand];
    end
end
preAvg  = mean(preVals,1);
postAvg = mean(postVals,1);
end