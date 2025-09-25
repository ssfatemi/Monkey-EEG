function [SIG, Force, info] = make_trials_SIG_Force(Data, varargin)
% MAKE_TRIALS_SIG_FORCE
% Build 2xW cell arrays (SIG, Force) for down/up classes from Data.*.* structs.
% - Pulls trials from the chosen segment field (default: 'Cuetoend_SIG')
% - Drops invalid/empty/NaN trials robustly
% - Time-aligns Force to EEG length via interpolation
% - Uses Force column 2 as target, then appends its first difference as column 2 (dy)
% - Keeps EEG channels 4:6 when available, else falls back to first 3 channels
%
% OUTPUTS
%   SIG   : 2xW cell, each cell [T_i x C] EEG (C<=3, chosen channels)
%   Force : 2xW cell, each cell [T_i x 2] [force, diff(force)]
%   info  : struct with bookkeeping (kept/dropped indices, counts, options)
%
% OPTIONS (name/value):
%   'SegmentField'    : 'Cuetoend_SIG' (default) or e.g. 'r1firstreward_SIG'
%   'EEGChannels'     : [4 5 6] (preferred channels; will fallback if not present)
%   'FallbackNch'     : 3  (when preferred channels not available, keep first N channels)
%   'ForceCol'        : 2  (which column in Force to use before diff)
%   'InterpMethod'    : 'linear'  (interp1 method)
%   'ExtrapVal'       : 'extrap'  (interp1 extrapolation)
%   'Verbose'         : true/false

% -------------------- Parse options --------------------
p = inputParser;
addParameter(p, 'SegmentField', 'Cuetoend_SIG');
addParameter(p, 'EEGChannels', [4 5 6]);
addParameter(p, 'FallbackNch', 3);
addParameter(p, 'ForceCol', 2);
addParameter(p, 'InterpMethod', 'linear');
addParameter(p, 'ExtrapVal', 'extrap');
addParameter(p, 'Verbose', true);
parse(p, varargin{:});
opt = p.Results;

% -------------------- Helpers --------------------
getField = @(S, f) (isfield(S, f) && ~isempty(S.(f))) .* S.(f);
mustGet  = @(S, f) assert(isfield(S,f), 'Field "%s" missing.', f);

% Verify expected sub-structs exist
mustGet(Data, 'downEEG');   mustGet(Data, 'upEEG');
mustGet(Data, 'downForce'); mustGet(Data, 'upForce');
seg = opt.SegmentField;

assert(isfield(Data.downEEG, seg) && isfield(Data.upEEG, seg), ...
    'Segment field "%s" not found in downEEG/upEEG.', seg);
assert(isfield(Data.downForce, seg) && isfield(Data.upForce, seg), ...
    'Segment field "%s" not found in downForce/upForce.', seg);

downEEG  = Data.downEEG.(seg);   upEEG  = Data.upEEG.(seg);
downFor  = Data.downForce.(seg); upFor  = Data.upForce.(seg);

N1 = size(downEEG, 2);
N2 = size(upEEG,   2);

SIGG   = cell(2, max(N1, N2));
Forcee = cell(2, max(N1, N2));

for i = 1:N1
    SIGG{1,i}   = downEEG{1,i};
    Forcee{1,i} = downFor{1,i};
end
for i = 1:N2
    SIGG{2,i}   = upEEG{1,i};
    Forcee{2,i} = upFor{1,i};
end

% -------------------- Robust validity masks --------------------
isValidTrial = @(X) ~isempty(X) && isnumeric(X) && any(~isnan(X(:)));
keep1 = false(1,N1);
keep2 = false(1,N2);
for i = 1:N1
    keep1(i) = isValidTrial(SIGG{1,i}) && isValidTrial(Forcee{1,i});
end
for i = 1:N2
    keep2(i) = isValidTrial(SIGG{2,i}) && isValidTrial(Forcee{2,i});
end

% Collect kept trials
SIG   = cell(2, nnz(keep1) + nnz(keep2)); % preallocate upper bound
Force = cell(2, nnz(keep1) + nnz(keep2));

idx1 = find(keep1);
idx2 = find(keep2);

SIG(1,1:numel(idx1))   = SIGG(1, idx1);
SIG(2,1:numel(idx2))   = SIGG(2, idx2);
Force(1,1:numel(idx1)) = Forcee(1, idx1);
Force(2,1:numel(idx2)) = Forcee(2, idx2);

N1k = numel(idx1);
N2k = numel(idx2);

% -------------------- Time-align Force to EEG length & add derivative ----
for i = 1:N1k
    [Force{1,i}, warn1] = local_interp_force_to_eeg(Force{1,i}, SIG{1,i}, opt.ForceCol, opt.InterpMethod, opt.ExtrapVal);
    if warn1 && opt.Verbose
        fprintf('[warn] down trial %d: Force interpolation encountered NaNs.\n', i);
    end
end
for i = 1:N2k
    [Force{2,i}, warn2] = local_interp_force_to_eeg(Force{2,i}, SIG{2,i}, opt.ForceCol, opt.InterpMethod, opt.ExtrapVal);
    if warn2 && opt.Verbose
        fprintf('[warn] up trial %d: Force interpolation encountered NaNs.\n', i);
    end
end

% -------------------- Select EEG channels 4:6 if available, else fallback ---
pickEEG = @(X) local_pick_channels(X, opt.EEGChannels, opt.FallbackNch);
for i = 1:N1k
    SIG{1,i} = pickEEG(SIG{1,i});
end
for i = 1:N2k
    SIG{2,i} = pickEEG(SIG{2,i});
end

% Trim trailing empties if preallocation oversized
SIG   = trim_empty_cells(SIG);
Force = trim_empty_cells(Force);

% -------------------- Info pack --------------------
info = struct();
info.N_down_in   = N1;
info.N_up_in     = N2;
info.keep_down   = idx1;
info.keep_up     = idx2;
info.N_down_kept = sum(~cellfun(@isempty, SIG(1,:)));
info.N_up_kept   = sum(~cellfun(@isempty, SIG(2,:)));
info.options     = opt;


if opt.Verbose
    fprintf('Kept %d/%d down trials and %d/%d up trials. (segment = %s)\n', ...
        N1k, N1, N2k, N2, seg);
end

end % ===== end function =====


% ======================== Local utilities ================================
function [Fout, hadWarn] = local_interp_force_to_eeg(Fin, EEG, forceCol, method, extrapVal)
% Interpolate Force (Fin) column 'forceCol' to match EEG length; add diff.
hadWarn = false;
Fout = [];
if isempty(Fin) || isempty(EEG), return; end
if size(Fin,2) < forceCol
    warning('Force has fewer than %d columns.', forceCol);
    hadWarn = true; return;
end
yi = Fin(:, forceCol);
if all(isnan(yi)) || isempty(yi)
    hadWarn = true; return;
end
xi = (1:size(yi,1)).';
xo = linspace(1, numel(yi), size(EEG,1)).';
yo = interp1(xi, yi, xo, method, extrapVal);
if any(isnan(yo)), hadWarn = true; end
yo = yo(:);
Fout = [yo, [0; diff(yo)]];
end

function Xsel = local_pick_channels(X, wantIdx, fallbackN)
% Prefer specific columns (e.g., 4:6). If not available, use first fallbackN columns.
if isempty(X), Xsel = X; return; end
C = size(X,2);
if all(wantIdx <= C)
    Xsel = X(:, wantIdx);
else
    Xsel = X(:, 1:min(fallbackN, C));
end
end

function C = trim_empty_cells(C)
% Trim trailing empty columns globally based on the latest non-empty cell in any row.
if isempty(C), return; end

lastIdx = zeros(size(C,1),1);
for r = 1:size(C,1)
    li = find(~cellfun(@isempty, C(r,:)), 1, 'last');
    if ~isempty(li), lastIdx(r) = li; end
end

if any(lastIdx)
    last_overall = max(lastIdx);
    C = C(:, 1:last_overall);   % safe global slice (no null assignment)
else
    C = C(:, []);               % keep shape: 2-by-0
end
end