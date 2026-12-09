function fig = plot_ozaki2_lu_30(T,opt)
%PLOT_OZAKI2_LU_30  Three vertically stacked comparison plots.
%
%  plot_ozaki2_lu_30(T)
%  plot_ozaki2_lu_30(T, struct('saveFiles',true))
%
%  X axis: Matrix No. (TestID, 1..30 in the full experiment).
%  Top:    normwise backward error, log axis.
%  Middle: componentwise backward error, log axis.
%  Bottom: total GEMM calls = modular integer GEMMs + auxiliary
%          low-precision GEMMs + FP64 fallback GEMMs (if any).
%  FP64 appears ONLY in the two error panels. NW-local-sign appears
%  ONLY in the GEMM count panel. Both baselines use black dotted lines.
%  A single boxed, one-row legend is centered beneath all three panels.
%  NW strategies use solid lines; CW strategies use dashed lines.
%
%  Requires table columns TestID, Strategy, NormBE, CompBE,
%  TotalN, LowPrecisionGEMMs, and Fallbacks (or TotalGEMMs).
%  To avoid rerunning the expensive experiment, load the saved T and call
%  this function directly.

    if nargin < 2 || isempty(opt), opt = struct(); end
    if ~isfield(opt,'saveFiles'), opt.saveFiles = false; end
    if ~isfield(opt,'plotPrefix'), opt.plotPrefix = 'ozaki2_lu_simple'; end

    strategies = {'NW-norm','NW-sign','CW-norm','CW-sign','CW-gemm', ...
                  'FP64','NW-local-sign'};
    legendLabels = [strategies(1:5), {'FP64 (base)','NW-local-sign (base)'}];
    panelCols = {1:6,1:6,[1:5 7]};
    colors = [ ...
        0.0000 0.4470 0.7410; ...  % NW-norm
        0.8500 0.3250 0.0980; ...  % NW-sign
        0.4660 0.6740 0.1880; ...  % CW-norm
        0.9290 0.6940 0.1250; ...  % CW-sign
        0.4940 0.1840 0.5560; ...  % CW-gemm
        0 0 0; 0 0 0];             % two black baselines
    markers = {'o','s','d','v','^','x','+'};
    lineStyles = {'-','-','--','--','--',':',':'};

    testIDs = unique(T.TestID(:).');
    nTests = numel(testIDs);
    nStrategies = numel(strategies);
    assert(all(ismember(strategies,T.Strategy)), ...
        'Missing baseline results. Run the full experiment.');
    E_norm = nan(nTests,nStrategies);
    E_comp = nan(nTests,nStrategies);
    counts = nan(nTests,nStrategies);

    for j = 1:nStrategies
        for i = 1:nTests
            mask = (T.TestID == testIDs(i)) & strcmp(T.Strategy,strategies{j});
            id = find(mask,1,'first');
            assert(isscalar(id),'Missing strategy %s for test %d.',strategies{j},testIDs(i));
            E_norm(i,j) = T.NormBE(id);
            E_comp(i,j) = T.CompBE(id);
            if ismember('TotalGEMMs',T.Properties.VariableNames)
                counts(i,j) = T.TotalGEMMs(id);
            else
                counts(i,j) = T.TotalN(id) + ...
                    T.LowPrecisionGEMMs(id) + T.Fallbacks(id);
            end
        end
    end

    fig = figure('Name','Ozaki-II block LU: 30 matrices', ...
        'Color','w','Units','pixels', ...
        'Position',[90 60 1280 1220]);
    set(fig,'PaperPositionMode','auto');

    % Reserve a strip at the bottom for one shared, horizontal legend.
    panelY = [0.755 0.455 0.155];  % larger inter-panel gaps for 18-pt text
    panelTitle = {'(a) Normwise backward error', ...
                  '(b) Componentwise backward error', ...
                  '(c) Matrix multiplication counts'};
    panelData = {E_norm,E_comp,counts};
    legendHandles = gobjects(nStrategies,1);
    fontsize = 18;
    titlesize = 18;
    legendsize = 18;

    for ip = 1:3
        ax = axes('Parent',fig,'Units','normalized', ...
            'Position',[0.115 panelY(ip) 0.825 0.190]);
        hold(ax,'on'); box(ax,'on');
        y = panelData{ip};
        selected = panelCols{ip};
        for j = selected
            h = plot(ax,testIDs,y(:,j),lineStyles{j}, ...
                'LineWidth',1.45,'Color',colors(j,:), ...
                'Marker',markers{j},'MarkerSize',5.5, ...
                'MarkerFaceColor','none', ...
                'DisplayName',legendLabels{j});
            if ip == 3, legendHandles(j)=h; end
        end
        % Excluded strategies must not influence the axis limits.
        y = y(:,selected);
        set(ax,'FontSize',fontsize,'LineWidth',0.9, ...
            'TickLabelInterpreter','tex','XTick',unique([1 5:5:30 nTests]));
        xlim(ax,[0.5 max(30,nTests)+0.5]);
        xlabel(ax,'Matrix No.','FontSize',fontsize);
        title(ax,panelTitle{ip},'FontSize',titlesize,'FontWeight','normal');
        grid(ax,'on');

        if ip <= 2
            set(ax,'YScale','log', ...
                'YTick',[1e-18 1e-14 1e-10], ...
                'YTickLabel',{'10^{-18}','10^{-14}','10^{-10}'});
            positive = y(isfinite(y) & y>0);
            if isempty(positive)
                ylim(ax,[1e-18 1e-10]);
            else
                % Keep the requested ticks, without clipping valid outliers.
                ylim(ax,[min(1e-18, min(positive)/1.3), ...
                         max(1e-10, max(positive)*1.3)]);
            end
            if ip == 1
                ylabel(ax,'Normwise error','FontSize',fontsize);
            else
                ylabel(ax,'Componentwise error','FontSize',fontsize);
            end
        else
            set(ax,'YScale','linear','YTick',[50 65 80 95 110]);
            validCounts = y(isfinite(y));
            if isempty(validCounts)
                ylim(ax,[50 110]);
            else
                % Values below 50 or above 110 remain visible; tick locations
                % still match the requested Carson--Ma-style figure.
                ylim(ax,[min(50,floor(min(validCounts)-2)), ...
                         max(110,ceil(max(validCounts)+2))]);
            end
            ylabel(ax,'# GEMMs','FontSize',fontsize);
        end

        if ip == 3
            % Legend-only FP64 handle: no FP64 data in the GEMM panel.
            legendHandles(6)=plot(ax,NaN,NaN,':k','Marker','x', ...
                'MarkerSize',5.5,'LineWidth',1.45,'DisplayName',legendLabels{6});
            lgd = legend(ax,legendHandles,legendLabels, ...
                'Location','none','Orientation','horizontal', ...
                'NumColumns',4, ...
                'FontSize',legendsize,'Box','on');
            lgd.ItemTokenSize = [16 9];
            lgd.Units = 'normalized';
            drawnow;
            legendPos = lgd.Position;
            legendPos(1) = (1-legendPos(3))/2;
            legendPos(2) = 0.018;
            lgd.Position = legendPos;
        end
    end

    if opt.saveFiles
        root = opt.plotPrefix;
        exportgraphics(fig,[root '_three_panels.png'],'Resolution',300);
        exportgraphics(fig,[root '_three_panels.pdf'],'ContentType','vector');
        savefig(fig,[root '_three_panels.fig']);
        fprintf('Saved three-panel figure: %s_three_panels.{png,pdf,fig}\n',root);
    end
end
