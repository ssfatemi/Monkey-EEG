function plot_regression_summary(OUT, subj)
% PLOT_REGRESSION_SUMMARY  خلاصه‌ی نتایج رگرسیون از OUT
% subj: (اختیاری) عنوان سابجکت برای تیتر

    if nargin<2, subj = ''; end
    Ftab = OUT.Feature_Number_Table(:);
    totP = OUT.totPearson_1;        % [L x 2]
    avgP = mean(totP,2);

    [Mx, IMx] = max(totP(:,1));
    [My, IMy] = max(totP(:,2));
    [Ma, IM ] = max(avgP);

    figure('Name','Regression Summary','Color','w');
    tiledlayout(2,2,'Padding','compact','TileSpacing','compact');

    % منحنی‌های Pearson
    nexttile([1 2]);
    hold on; grid on; box on;
    plot(Ftab, totP(:,1), '-*', 'DisplayName','x (Force)');
    plot(Ftab, totP(:,2), '-o', 'DisplayName','y (diff Force)');
    plot(Ftab, avgP,      'k',  'DisplayName','avg');
    % علامت نقاط ماکزیمم
    plot(Ftab(IMx), totP(IMx,1), 'r*', 'MarkerSize',8,'DisplayName','x max');
    plot(Ftab(IMy), totP(IMy,2), 'bo', 'MarkerSize',8,'DisplayName','y max');
    plot(Ftab(IM ), avgP(IM ),   'ks', 'MarkerSize',8,'DisplayName','avg max');
    xlabel('#features'); ylabel('Pearson');
    if isempty(subj)
        title('K-fold Pearson vs #features');
    else
        title(sprintf('K-fold Pearson vs #features — %s', subj));
    end
    legend('Location','best'); hold off;

    % باکس‌پلات/خلاصه تست folds (اگر خواستی مقایسه کنی)
    P = OUT.Pearson_1;  % [K x 4] = [train x,y, test x,y]
    if ~isempty(P)
        nexttile;
        boxchart([P(:,3) P(:,4)]); 
        set(gca,'XTickLabel',{'test x','test y'});
        title('Fold-wise test Pearson');
        grid on;

        nexttile;
        bar([mean(P(:,3),'omitnan'), mean(P(:,4),'omitnan')]);
        set(gca,'XTickLabel',{'test x','test y'});
        ylabel('mean Pearson'); title('Mean test Pearson');
        grid on;
    end
end
