function plot_trials_overview(SIG, Force, eegChans, opts)
% PLOT_TRIALS_OVERVIEW
% Plot Force plus multiple EEG channels stacked vertically (after trial deletions).
%
% INPUTS
%   SIG       : 2xW cell, each cell [T_i x C] (EEG per trial)
%   Force     : 2xW cell, each cell [T_i x D] (col 1 = primary force per trial)
%   eegChans  : vector of channel indices, e.g., [1 2 3]
%   opts      : optional struct:
%       .forceCol     (default 1)       which Force column to plot
%       .titleStr     (default '')      figure title (top panel)
%       .ylineVals    (default [])      yline values for Force, e.g., [0.5 0.25]
%       .normalizeEEG (default false)   z-score each EEG channel before plotting
%       .lineWidth    (default 1)       plot line width
%
% Example:
%   plot_trials_overview(SIG, Force, [1 2 3], struct('ylineVals',[0.5 0.25]));

    % ---------- opts defaults ----------
    if nargin < 4 || isempty(opts), opts = struct(); end
    def.forceCol     = 1;
    def.titleStr     = '';
    def.ylineVals    = [];
    def.normalizeEEG = false;
    def.lineWidth    = 1;
    f = fieldnames(def);
    for i=1:numel(f)
        if ~isfield(opts,f{i}) || isempty(opts.(f{i}))
            opts.(f{i}) = def.(f{i});
        end
    end

    % ---------- args checks ----------
    if nargin < 3 || isempty(eegChans), eegChans = 1; end
    if ~isvector(eegChans), error('eegChans must be a vector.'); end
    eegChans = eegChans(:).'; % enforce row vector

    % ---------- discover N1/N2 (last non-empty per row) ----------
    N1 = find(~cellfun(@isempty, SIG(1,:)), 1, 'last'); if isempty(N1), N1=0; end
    N2 = find(~cellfun(@isempty, SIG(2,:)), 1, 'last'); if isempty(N2), N2=0; end

    % ---------- concatenate Force across trials ----------
    F_down = cellfun(@(x) x(:,opts.forceCol), Force(1,1:N1), 'UniformOutput', false);
    F_up   = cellfun(@(x) x(:,opts.forceCol), Force(2,1:N2), 'UniformOutput', false);
    force_plot = vertcat(F_down{:}, F_up{:});

    % ---------- compute trial boundaries once ----------
    segLens = [cellfun(@(x) size(x,1), Force(1,1:N1)), cellfun(@(x) size(x,1), Force(2,1:N2))];
    edges = [0, cumsum(segLens)];   % cumulative lengths, used for xline
    totalTrials = N1 + N2;

    % ---------- prepare EEG vectors per requested channel ----------
    K = numel(eegChans);
    eegPlots = cell(1,K); % each entry is a column vector
    for k = 1:K
        ch = eegChans(k);
        E_down = cellfun(@(x) safeCol(x, ch), SIG(1,1:N1), 'UniformOutput', false);
        E_up   = cellfun(@(x) safeCol(x, ch), SIG(2,1:N2), 'UniformOutput', false);
        eeg_k  = vertcat(E_down{:}, E_up{:});
        if opts.normalizeEEG && ~isempty(eeg_k)
            eeg_k = zscore(eeg_k);
        end
        eegPlots{k} = eeg_k;
    end

    % ---------- sanity checks ----------
    LEN_cells = sum(segLens);
    if numel(force_plot) ~= LEN_cells
        error('Force series length does not match total trial length.');
    end

    % ---------- plotting layout (vertical stack) ----------
    % Row 1: Force
    % Rows 2..(K+1): EEG channels (one per row)
    figure('Name','Trials Overview (vertical)','Color','w');
    tlo = tiledlayout(1+K, 1, 'Padding','compact', 'TileSpacing','compact');

    % ----- Row 1: Force -----
    axForce = nexttile(tlo, 1);
    plot(force_plot,'LineWidth',opts.lineWidth);
    ylabel('Force');
    title(nonempty(opts.titleStr,'Force & EEG after deletions'));
    hold on;
    % optional ylines on Force
    for yv = opts.ylineVals
        yline(yv,'-.');
    end
    % boundaries and trial numbering
    addBoundariesAndLabels(edges, totalTrials, N1);
    hold off;

    % ----- Rows 2..(K+1): EEG channels -----
    axesList = gobjects(1, K);
    for k = 1:K
        axesList(k) = nexttile(tlo, 1+k);
        plot(eegPlots{k}, 'LineWidth', opts.lineWidth); hold on;
        ylim([-5000 5000]);
        addBoundariesAndLabels(edges, totalTrials, N1);
        hold off;
        ylabel(sprintf('EEG ch%d', eegChans(k)));
        if k == K, xlabel('samples'); end
        title(sprintf('EEG ch %d', eegChans(k)));
    end

    % Link x-axes so zoom/pan is synchronized
    if K > 0
        linkaxes([axForce, axesList], 'x');
    end
end

% ===== helper: draw boundaries and trial labels =====
function addBoundariesAndLabels(edges, totalTrials, N1)
% Draw xlines for trial boundaries and label each trial number
    yL = ylim;
    yText = yL(1) + 0.85*(yL(2)-yL(1));
    for i = 1:totalTrials
        xL = edges(i) + 1; 
        xR = edges(i+1);
        xline(xR + 0.5, ':'); % boundary line at end of trial
        if i <= N1
            text(xL + round(0.02*(xR - xL + 1)), yText, num2str(i), 'Color','r');
        else
            text(xL + round(0.02*(xR - xL + 1)), yText, num2str(i), 'Color','b');
        end
    end
end

% ===== helper: safe column extract =====
function v = safeCol(M, c)
    if isempty(M) || size(M,2) < c
        v = zeros(0,1);
    else
        v = M(:,c);
    end
end

% ===== helper: nonempty string =====
function s = nonempty(a, fallback)
    if (isstring(a) || ischar(a)) && strlength(string(a))>0
        s = char(a);
    else
        s = fallback;
    end
end