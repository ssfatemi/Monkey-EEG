function OUT = feat_extraction(SIG, Force, opts)
% FEAT_EXTRACT_SAFE1 – Feature extraction from EEG and force data without
% touching any plotting variables.
%
% INPUTS:
%   SIG   : 2×W cell, each cell [T_i×C] EEG for a trial
%   Force : 2×W cell, each cell [T_i×D] force/position for a trial
%   opts  : optional struct with fields:
%       .FeatOutlierRemov ('nn' – do nothing, 'n' – fill outliers via filloutliers)
%       .remove_channels  ('on' | 'off')
%       .selected_ch      (list of EEG channels to keep)
%       .sp_filter        ('off' | 'car' | 'lap')
%       .Fs               (sampling rate)
%       .lag, .lpc, .Ndown
%       .XLocs, .YLocs, .ZLocs (electrode coordinates for Laplacian)
%
% OUTPUTS (struct OUT):
%   .features_1, .final_target_1, .y_1, .eeg_data_feat, .pos_data_feat
%   .labelss : class label per trial
%   .N1, .N2 : number of trials in each class

arguments
    SIG
    Force
    opts.FeatOutlierRemov  char   = 'nn'        % 'nn' = no removal; 'n' = fill outliers
    opts.remove_channels   char   = 'off'
    opts.selected_ch               = 1:3        % selected EEG channels
    opts.sp_filter                 = "off"
    opts.Fs                double = 1000
    opts.lag               double = 4
    opts.lpc               double = 1
    opts.Ndown             double = 100
    opts.XLocs                    = []
    opts.YLocs                    = []
    opts.ZLocs                    = []
end

% -- Determine number of trials in class 1 and class 2 (robust to empties)
N1 = find(~cellfun(@isempty, SIG(1,:)), 1, 'last');
if isempty(N1), N1 = 0; end
N2 = find(~cellfun(@isempty, SIG(2,:)), 1, 'last');
if isempty(N2), N2 = 0; end

% -- Concatenate trials from both classes into 1×(N1+N2) cell arrays
EEG_FB = [SIG(1,1:N1),   SIG(2,1:N2)];
POS_FB = [Force(1,1:N1), Force(2,1:N2)];
labelss = [ones(1,N1), 2*ones(1,N2)];

% -- Optional channel selection on EEG
if strcmpi(opts.remove_channels,'on') && ~isempty(opts.selected_ch)
    EEG_FB = cellfun(@(x) x(:, opts.selected_ch), EEG_FB, 'UniformOutput', false);
    fprintf("[feat] kept only selected channels\n");
end

% -- Build continuous time series from trials
eeg_data_feat = [];
if ~isempty(EEG_FB)
    % vertcat is safer here than cell2mat(EEG_FB')
    eeg_data_feat = vertcat(EEG_FB{:});  % [T_total × C]
end
pos_data_feat = [];
if ~isempty(POS_FB)
    pos_data_feat = vertcat(POS_FB{:});  % [T_total × D]
end

% -- Optional outlier handling on EEG
if strcmpi(opts.FeatOutlierRemov,'n') && ~isempty(eeg_data_feat)
    eeg_data_feat = filloutliers(eeg_data_feat, 'linear', 'median');
    fprintf('[feat] EEG outliers filled (linear over median)\n');
end

% -- Spatial filtering (surface Laplacian or CAR)
switch lower(string(opts.sp_filter))
    case "lap"
        if ~isempty(opts.XLocs) && ~isempty(opts.YLocs) && ~isempty(opts.ZLocs)
            [surf_lap,~,~] = laplacian_perrinX(eeg_data_feat', opts.XLocs, opts.YLocs, opts.ZLocs);
            y_1 = surf_lap';
            fprintf("[feat] surface Laplacian applied\n");
        else
            warning('[feat] electrode coordinates missing for Laplacian; using raw EEG.');
            y_1 = eeg_data_feat;
        end
    case "car"
        y_1 = myCAR(eeg_data_feat);
        fprintf("[feat] common average reference (CAR) applied\n");
    otherwise
        y_1 = eeg_data_feat;
        fprintf("[feat] spatial filter: off\n");
end

% -- Feature extraction
lag   = opts.lag;
lpc   = opts.lpc;
Ndown = opts.Ndown;
Fs    = opts.Fs;

% Call your existing feature function (must be on path)
[features_1, final_target_1] = amp_features_filter(y_1, pos_data_feat, Fs, lag, lpc, Ndown);

% -- Pack outputs
OUT.features_1     = features_1;
OUT.final_target_1 = final_target_1;
OUT.y_1            = y_1;
OUT.eeg_data_feat  = eeg_data_feat;
OUT.pos_data_feat  = pos_data_feat;
OUT.labelss        = labelss;
OUT.N1             = N1;
OUT.N2             = N2;
end