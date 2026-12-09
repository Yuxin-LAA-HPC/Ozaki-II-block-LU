function fig = plot_ozaki2_lu_iter_gemms(T,traces,opt)
%PLOT_OZAKI2_LU_ITER_GEMMS  GEMM counts versus iteration for 10 matrices.
%
%  fig = plot_ozaki2_lu_iter_gemms(T,traces,opt)
%
% The figure uses a 5-by-2 layout. Each subplot corresponds to one test
% matrix: the left column contains the five matrices with cond(A)=1e4
% (modes 1:5), and the right column contains the five matrices with
% cond(A)=1e10 (modes 1:5). The horizontal axis is the iteration number
% (1:7 trailing updates for n=256, nb=32), and the vertical axis is
%   #GEMMs = #integer modular GEMMs + #extra low-precision GEMMs
%            + #FP64 fallback GEMMs.
%
% FP64 is omitted; the nonadaptive NW-local-sign baseline is black dotted. The
% fonts, line styles, colors, and legend format are kept consistent with
% plot_ozaki2_lu_30.m.

    if nargin < 3 || isempty(opt), opt = struct(); end
    if ~isfield(opt,'saveFiles'), opt.saveFiles = false; end
    if ~isfield(opt,'plotPrefix'), opt.plotPrefix = 'ozaki2_lu_simple'; end

    fontsize = 18;
    titlesize = 18;
    legendsize = 18;

    strategies = {'NW-norm','NW-sign','CW-norm','CW-sign','CW-gemm','NW-local-sign'};
    legendLabels = [strategies(1:5), {'NW-local-sign (base)'}];
    % Locate trace columns by strategy name, rather than silently using
    % stale columns from the old experimental suite.
    firstNames=T.Strategy(T.TestID==T.TestID(1));
    [found,strategyCols]=ismember(strategies,firstNames);
    assert(all(found),'Results do not contain all six GEMM strategies.');
    colors = [ ...
        0.0000 0.4470 0.7410; ...  % NW-norm
        0.8500 0.3250 0.0980; ...  % NW-sign
        0.4660 0.6740 0.1880; ...  % CW-norm
        0.9290 0.6940 0.1250; ...  % CW-sign
        0.4940 0.1840 0.5560; ...  % CW-gemm
        0 0 0];                    % NW-local-sign
    markers = {'o','s','d','v','^','+'};
    lineStyles = {'-','-','--','--','--',':'};

    targetKappas = [1e4, 1e10];
    modes = 1:5;
    nUpdates = max(cellfun(@numel,traces(:)));
    nStrategies = numel(strategies);
    assert(all(ismember(strategies,T.Strategy)),'Missing baseline results.');

    % counts(row,col,js): row=mode (1:5), col=1 for 1e4 and col=2 for 1e10.
    counts = nan(numel(modes), numel(targetKappas), nUpdates, nStrategies);
    testIDs = nan(numel(modes), numel(targetKappas));

    for ik = 1:numel(targetKappas)
        for im = 1:numel(modes)
            idx = find(T.Kappa==targetKappas(ik) & T.Mode==modes(im), 1, 'first');
            if isempty(idx), continue; end
            tid = T.TestID(idx);
            testIDs(im,ik) = tid;
            for js = 1:nStrategies
                if tid>size(traces,1) || strategyCols(js)>size(traces,2)
                    error('Missing trace for test %d, strategy %s.',tid,strategies{js});
                end
                d = traces{tid,strategyCols(js)};
                for s = 1:min(nUpdates,numel(d))
                    counts(im,ik,s,js) = d(s).N + d(s).extraLowGEMMs + double(d(s).fallback);
                end
            end
        end
    end
    if any(~isfinite(testIDs(:)))
        error('Both conditions 1e4 and 1e10, with modes 1:5, must be present in T.');
    end

    validCounts = counts(isfinite(counts));
    if isempty(validCounts)
        yLimits = [7 21];
    else
        yLimits = [min(7,floor(min(validCounts)-1)), max(21,ceil(max(validCounts)+1))];
    end

    fig = figure('Name','Ozaki-II block LU: GEMM counts versus iteration', ...
        'Color','w','Units','pixels','Position',[80 40 800 1500]);
    set(fig,'PaperPositionMode','auto');

    % Reserve substantially more *physical* vertical space between panels.
    % The previous 0.06 normalized gap was not sufficient for 18-pt title,
    % x ticks and xlabel when the PDF was rendered.  Here each gap is
    % 0.092*4500 = 414 pixels after increasing the figure height 1.8x.
    leftX = 0.085;
    rightX = 0.545;
    axW = 0.375;
    axH = 0.088;
    yRows = [0.845 0.670 0.495 0.320 0.145];

    legendHandles = gobjects(nStrategies,1);
    letters = 'abcdefghij';

    for im = 1:numel(modes)
        for ik = 1:numel(targetKappas)
            if ik == 1
                axX = leftX;
            else
                axX = rightX;
            end
            ax = axes('Parent',fig,'Units','normalized', ...
                'Position',[axX yRows(im) axW axH]);
            hold(ax,'on'); box(ax,'on');

            for js = 1:nStrategies
                y = reshape(counts(im,ik,:,js),1,[]);
                h = plot(ax,1:nUpdates,y,lineStyles{js}, ...
                    'LineWidth',1.45,'Color',colors(js,:), ...
                    'Marker',markers{js},'MarkerSize',5.5, ...
                    'MarkerFaceColor','none','DisplayName',legendLabels{js});
                if im==1 && ik==1
                    legendHandles(js)=h;
                end
            end

            set(ax,'FontSize',fontsize,'LineWidth',0.9, ...
                'XTick',1:nUpdates,'YTick',[8 12 16 20],'YScale','linear');
            xlim(ax,[0.5 nUpdates+0.5]);
            ylim(ax,yLimits);
            xlabel(ax,'Iteration','FontSize',fontsize);
            ylabel(ax,'# GEMMs','FontSize',fontsize);
            % Render the full kappa expression and typewriter-style mode
            % together inside LaTeX math mode (not as a mix of tex/text).
            panelIndex = 2*(im-1)+ik;
            panelTitle = sprintf('(%c) $\\kappa_2(A)=10^{%d},\\;\\mathtt{mode}=%d$', ...
                letters(panelIndex),round(log10(targetKappas(ik))),modes(im));
            title(ax,panelTitle,'Interpreter','latex', ...
                'FontSize',titlesize,'FontWeight','normal');
            grid(ax,'on');
        end
    end

    lgd = legend(legendHandles,legendLabels, ...
        'Location','none','Orientation','horizontal','NumColumns',3, ...
        'FontSize',legendsize,'Box','on');
    lgd.ItemTokenSize = [16 9];
    lgd.Units = 'normalized';
    drawnow;
    pos = lgd.Position;
    pos(1) = (1-pos(3))/2;
    pos(2) = 0.012;  % Lower legend to avoid overlap with bottom x-axis labels.
    lgd.Position = pos;

    if opt.saveFiles
        root = opt.plotPrefix;
        exportgraphics(fig,[root '_iter_gemm_counts.png'],'Resolution',300);
        exportgraphics(fig,[root '_iter_gemm_counts.pdf'],'ContentType','vector');
        savefig(fig,[root '_iter_gemm_counts.fig']);
        fprintf('Saved iteration-count figure: %s_iter_gemm_counts.{png,pdf,fig}\n',root);
    end
end
