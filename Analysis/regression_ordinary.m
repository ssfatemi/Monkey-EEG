function OUT = regression_ordinary(features_1, final_target_1, opts)
% REGRESSION_ORDINARY_SCHEME_SAFE
% Single-model regression with K-fold CV and feature selection.
%
% Inputs:
%   features_1      : feature matrix [N × F]
%   final_target_1  : target matrix [N × ≥2] (col1=x, col2=y)
%   opts            : optional struct of parameters (see defaults below)
%
% Output:
%   OUT.reg_results_avg : aggregate results (correlation, R2, etc.)

    % --- Defaults and opts merge ---
    if nargin < 3 || isempty(opts), opts = struct(); end
    def.Fs               = 1000;
    def.i_sub            = 'NA';
    def.METHOD           = 'LS';     % 'LS'|'ridge'|'rob'|'PLS'|'gpr'|'svr'
    def.FeatOutlierRemov = 'nn';     % 'nn' (no removal) | 'y' (apply filloutliers)
    def.FeatSelection    = 'y';      % 'y' (enable feature selection) | 'n'
    def.FS_type          = 'corr';   % 'corr'|'mi'|'f_test'|'pls'
    def.K                = 10;
    def.FeatStep         = 5;
    def.OutputSmoothing  = 'y';      % 'y' | 'n'
    def.SaveResults      = 'n';      % 'y' | 'n'
    def.SaveName         = '';

    f = fieldnames(def);
    for i = 1:numel(f)
        if ~isfield(opts,f{i}) || isempty(opts.(f{i}))
            opts.(f{i}) = def.(f{i});
        end
    end

    % --- Input checks ---
    assert(ismatrix(features_1) && ~isempty(features_1), 'features_1 is invalid.');
    assert(ismatrix(final_target_1) && size(final_target_1,2) >= 2, ...
        'final_target_1 must have at least two columns.');
    N = size(features_1,1);
    assert(size(final_target_1,1) == N, ...
        'Row counts of features_1 and final_target_1 must match.');

    % --- Locals ---
    Fs        = opts.Fs;
    sub_no    = opts.i_sub;
    METHOD    = upper(opts.METHOD);
    FS_type   = lower(opts.FS_type);
    FeatSelOn = strcmpi(opts.FeatSelection,'y');
    SmoothOn  = strcmpi(opts.OutputSmoothing,'y');
    SaveOn    = strcmpi(opts.SaveResults,'y');

    % Optional feature outlier handling
    if strcmpi(opts.FeatOutlierRemov,'y')
        features_1 = filloutliers(features_1,'linear','median');
    end

    % Feature-count sweep
    Fmax = size(features_1,2);
    step = max(1, round(opts.FeatStep));
    Feature_Number_Table = 5:step:Fmax;
    if isempty(Feature_Number_Table), Feature_Number_Table = Fmax; end
    LLL = numel(Feature_Number_Table);

    % K-fold selection
    K = max(2, round(opts.K));
    if K > N, K = max(2, min(10, floor(N/2))); end

    % Result containers
    totPearson_1 = zeros(LLL,2);
    totRs_1      = zeros(LLL,2);
    SelectedFeatureIndex = cell(2,K);
    W_reg_Box = cell(2,K);
    RegTime   = zeros(1,K);
    Pearson_1 = zeros(K,4);   % [train x, train y, test x, test y]
    NRMSE_1   = zeros(K,4);
    R2_1      = zeros(K,4);

    % Partitioning
    useCVP = true;
    try
        cvp = cvpartition(N,'KFold',K);
    catch
        useCVP = false;
        edges = round(linspace(0,N,K+1));
        folds = arrayfun(@(k) (edges(k)+1):edges(k+1), 1:K, 'UniformOutput', false);
    end

    % === Sweep over number of features ===
    for iFi = 1:LLL
        Fsel = Feature_Number_Table(iFi);

        for k = 1:K
            % Train/Test split
            if useCVP
                trIdx = training(cvp,k);
                teIdx = test(cvp,k);
            else
                teIdx = ismember(1:N, folds{k});
                trIdx = ~teIdx;
            end

            featTR_1 = features_1(trIdx,:);
            featTE_1 = features_1(teIdx,:);
            YTR_1    = final_target_1(trIdx,1:2);
            YTE_1    = final_target_1(teIdx,1:2);

            % Standardize features and targets (fit on train, apply to test)
            [featTR_1, muF, sigF] = zscore(featTR_1);
            sigF(sigF==0) = 1;
            featTE_1 = (featTE_1 - muF) ./ sigF;

            [YTR_1, muY, sigY] = zscore(YTR_1);
            sigY(sigY==0) = 1;
            YTE_1  = (YTE_1 - muY) ./ sigY;

            % --- Feature selection ---
            if FeatSelOn
                switch FS_type
                    case 'corr'
                        % Absolute correlation ranking
                        corrtype = 'abs';
                        [~, idxfs_1_x] = FeatScorr(featTR_1, YTR_1(:,1), corrtype);
                        [~, idxfs_1_y] = FeatScorr(featTR_1, YTR_1(:,2), corrtype);

                    case 'mi'
                        % User-supplied function should return ranked indices
                        [idxfs_1_x, idxfs_1_y] = myMIfeat(featTR_1, YTR_1);

                    case 'f_test'
                        s1 = fsrftest(featTR_1, YTR_1(:,1));
                        s2 = fsrftest(featTR_1, YTR_1(:,2));
                        [~, idxfs_1_x] = sort(s1, 'descend');
                        [~, idxfs_1_y] = sort(s2, 'descend');

                    case 'pls'
                        % Use PLS component space; ncomp capped by feature count
                        ncomp = min(max(1,Fsel), size(featTR_1,2)-1);
                        [XLx,~,~,~,~,~,~,~] = plsregress(featTR_1, YTR_1(:,1), ncomp);
                        [XLy,~,~,~,~,~,~,~] = plsregress(featTR_1, YTR_1(:,2), ncomp);
                        featTR_1_x = featTR_1 * (XLx * XLx');
                        featTR_1_y = featTR_1 * (XLy * XLy');
                        featTE_1_x = featTE_1 * (XLx * XLx');
                        featTE_1_y = featTE_1 * (XLy * XLy');
                        idxfs_1_x = 1:ncomp;
                        idxfs_1_y = 1:ncomp;
                end

                % Slice by ranking for non-PLS cases
                if ~strcmpi(FS_type,'pls')
                    Fsel_x = min(Fsel, numel(idxfs_1_x));
                    Fsel_y = min(Fsel, numel(idxfs_1_y));
                    idxfs_1_x = idxfs_1_x(1:Fsel_x);
                    idxfs_1_y = idxfs_1_y(1:Fsel_y);

                    featTR_1_x = featTR_1(:, idxfs_1_x);
                    featTE_1_x = featTE_1(:, idxfs_1_x);
                    featTR_1_y = featTR_1(:, idxfs_1_y);
                    featTE_1_y = featTE_1(:, idxfs_1_y);
                end
            else
                % No feature selection
                featTR_1_x = featTR_1; featTE_1_x = featTE_1;
                featTR_1_y = featTR_1; featTE_1_y = featTE_1;
                idxfs_1_x  = 1:size(featTR_1,2);
                idxfs_1_y  = idxfs_1_x;
            end

            % Store selected feature indices
            SelectedFeatureIndex{1,k} = idxfs_1_x(:).';
            SelectedFeatureIndex{2,k} = idxfs_1_y(:).';

            % --- Regression ---
            tic;
            switch METHOD
                case 'LS'
                    [W_1_x, Ypr_1_x] = myLSreg_Mono(featTR_1_x, YTR_1(:,1), 'ls');
                    [W_1_y, Ypr_1_y] = myLSreg_Mono(featTR_1_y, YTR_1(:,2), 'ls');

                case 'RIDGE'
                    [W_1_x, Ypr_1_x] = myRidge(featTR_1_x, YTR_1(:,1));
                    [W_1_y, Ypr_1_y] = myRidge(featTR_1_y, YTR_1(:,2));

                case 'ROB'
                    % Robust for x; LS for y
                    Wx      = robustfit(featTR_1_x, YTR_1(:,1), 'huber');
                    Ypr_1_x = [ones(size(featTR_1_x,1),1), featTR_1_x] * Wx;
                    [W_1_y, Ypr_1_y] = myLSreg_Mono(featTR_1_y, YTR_1(:,2), 'ls');
                    W_1_x = Wx;

                case 'PLS'
                    % Fit LS in the selected component space
                    [W_1_x, Ypr_1_x] = myLSreg_Mono(featTR_1_x, YTR_1(:,1), 'ls');
                    [W_1_y, Ypr_1_y] = myLSreg_Mono(featTR_1_y, YTR_1(:,2), 'ls');

                case 'GPR'
                    Sigmax = 0.1; Sigmay = 2;
                    mdlx = fitrgp(featTR_1_x, YTR_1(:,1), 'BasisFunction','none', ...
                                  'KernelFunction','squaredexponential', 'ConstantSigma',true, 'Sigma',Sigmax);
                    mdly = fitrgp(featTR_1_y, YTR_1(:,2), 'BasisFunction','none', ...
                                  'KernelFunction','squaredexponential', 'ConstantSigma',true, 'Sigma',Sigmay);
                    Ypr_1_x = resubPredict(mdlx);
                    Ypr_1_y = resubPredict(mdly);
                    W_1_x = mdlx; W_1_y = mdly;

                case 'SVR'
                    mdlx = fitrsvm(featTR_1_x, YTR_1(:,1), 'KernelFunction','gaussian','KernelScale','auto');
                    mdly = fitrsvm(featTR_1_y, YTR_1(:,2), 'KernelFunction','gaussian','KernelScale','auto');
                    Ypr_1_x = resubPredict(mdlx);
                    Ypr_1_y = resubPredict(mdly);
                    W_1_x = mdlx; W_1_y = mdly;

                otherwise
                    error('opts.METHOD has an invalid value.');
            end
            RegTime(1,k) = toc;

            W_reg_Box{1,k} = W_1_x;
            W_reg_Box{2,k} = W_1_y;

            % --- Train metrics ---
            Ypr_tr_1 = [Ypr_1_x, Ypr_1_y];
            [Pearsonx, NRMSEx, R2x] = my_GoodnessFit(YTR_1, Ypr_tr_1, size(featTR_1_x,2), 0);
            Pearson_1(k,1:2) = [Pearsonx(1,1), Pearsonx(1,2)];
            NRMSE_1(k,1:2)   = [NRMSEx(1,1),  NRMSEx(1,2)];
            R2_1(k,1:2)      = [R2x(1,1),     R2x(1,2)];

            % --- Test prediction ---
            switch METHOD
                case {'LS','RIDGE','ROB','PLS'}
                    Ypr_x = [ones(size(featTE_1_x,1),1), featTE_1_x] * W_1_x;
                    Ypr_y = [ones(size(featTE_1_y,1),1), featTE_1_y] * W_1_y;
                    Ypr_te_1 = [Ypr_x, Ypr_y];
                case {'GPR','SVR'}
                    if isa(W_1_x,'RegressionGP') || isa(W_1_x,'RegressionSVM')
                        Ypr_x = predict(W_1_x, featTE_1_x);
                        Ypr_y = predict(W_1_y, featTE_1_y);
                        Ypr_te_1 = [Ypr_x, Ypr_y];
                    else
                        error('GPR/SVR models were not constructed correctly.');
                    end
            end

            % Optional smoothing of predictions
            if SmoothOn
                w = max(3, 2*(Fs/100) + 1);
                Ypr_te_1 = [smooth(Ypr_te_1(:,1), w), smooth(Ypr_te_1(:,2), w)];
            end

            % --- Test metrics ---
            [Pearsonx, NRMSEx, R2x] = my_GoodnessFit(YTE_1, Ypr_te_1, size(featTE_1_x,2), 0);
            Pearson_1(k,3:4) = [Pearsonx(1,1), Pearsonx(1,2)];
            NRMSE_1(k,3:4)   = [NRMSEx(1,1),  NRMSEx(1,2)];
            R2_1(k,3:4)      = [R2x(1,1),     R2x(1,2)];
        end % K-fold loop

        % Fold averages for this feature count
        totPearson_1(iFi,:) = [mean(Pearson_1(:,3),'omitnan'), mean(Pearson_1(:,4),'omitnan')];
        totRs_1(iFi,:)      = [mean(R2_1(:,3),'omitnan'),     mean(R2_1(:,4),'omitnan')];
    end % feature-count loop

    % --- Aggregate + report ---
    avg = mean(totPearson_1, 2);
    [Mx, IMx] = max(totPearson_1(:,1));
    [My, IMy] = max(totPearson_1(:,2));
    [M , IM ] = max(avg);

    fprintf("\n");
    fprintf("x-corr@max: %.4f  at #feat=%d\n", Mx, Feature_Number_Table(IMx));
    fprintf("y-corr@max: %.4f  at #feat=%d\n", My, Feature_Number_Table(IMy));
    fprintf("max avg corr: %.4f at #feat=%d\n", M, Feature_Number_Table(IM));

    reg_results_avg.sub_no               = char(sub_no);
    reg_results_avg.Fs                   = Fs;
    reg_results_avg.Method               = char(METHOD);
    reg_results_avg.MaxCorr_xy           = [Mx, My];
    reg_results_avg.feat_no_MaxCorr_xy   = [Feature_Number_Table(IMx), Feature_Number_Table(IMy)];
    reg_results_avg.systemavg_corr_no    = [M, Feature_Number_Table(IM)];
    reg_results_avg.SelectedFeatureIndex = SelectedFeatureIndex;
    reg_results_avg.Pearson_xy           = Pearson_1;
    reg_results_avg.feat_selection       = char(FS_type);
    reg_results_avg.feat_number          = Feature_Number_Table;
    reg_results_avg.date                 = sprintf('Date: %s', datestr(datetime('now')));

    % Save if requested
    if SaveOn
        if isempty(opts.SaveName)
            savename = sprintf('reg_results_sub_%s_ordinary_%s.mat', reg_results_avg.sub_no, reg_results_avg.Method);
        else
            savename = opts.SaveName;
        end
        save(savename, 'reg_results_avg');
    end

    % Package outputs
    OUT.reg_results_avg      = reg_results_avg;
    OUT.SelectedFeatureIndex = SelectedFeatureIndex;
    OUT.W_reg_Box            = W_reg_Box;
    OUT.Pearson_1            = Pearson_1;
    OUT.NRMSE_1              = NRMSE_1;
    OUT.R2_1                 = R2_1;
    OUT.Feature_Number_Table = Feature_Number_Table;
    OUT.totPearson_1         = totPearson_1;
    OUT.totRs_1              = totRs_1;
end
