% matlab_scripts/preprocess_signal.m
function TT = preprocess_signal(inputPath, outDir)

    % 1) Cargar datos
    S = load(inputPath);
    
    % Detectar automáticamente el nombre del campo
    fn = fieldnames(S);
    acc = S.(fn{1})(:);   % vector de aceleración
    
    % Frecuencia de muestreo del rollingBearingDataset
    fs = 25;  % Hz (ajusta si tu dataset indica otro valor)
    
    % Construir vector de tiempo
    N = length(acc);
    t = (0:N-1)'/fs;
    
    % 2) Validar tiempo creciente
    assert(all(diff(t) > 0), 'El tiempo debe ser estrictamente creciente');
    
    % 3) Detrend y normalización
    acc_d = detrend(acc,1);
    acc_n = acc_d / max(abs(acc_d));
    
    % 4) Filtro pasa-altos para eliminar DC
    hp = designfilt('highpassiir','FilterOrder',4, ...
        'HalfPowerFrequency',1,'SampleRate',fs);
    acc_f = filtfilt(hp, acc_n);
    
    % 5) Construir timetable
    TT = timetable(seconds(t), acc_f, 'VariableNames', {'acc'});
    TT.Properties.UserData.fs = fs;
    
    % Struct para interoperar con Python
    proc.t = t;
    proc.acc = acc_f;
    proc.fs = fs;
    
    % 6) QA: gráfico cruda vs procesada
    figure;
    subplot(2,1,1); plot(t,acc); title('Señal cruda'); xlabel('s'); ylabel('acc');
    subplot(2,1,2); plot(t,acc_f); title('Señal procesada'); xlabel('s'); ylabel('acc');
    
    % 7) Guardar con nombre del archivo original
    if ~exist(outDir,'dir'), mkdir(outDir); end
    [~,name,~] = fileparts(inputPath);
    save(fullfile(outDir,[name '_proc.mat']),'proc','-v7.3');
    
    T = timetable(seconds(t), acc_f, 'VariableNames', {'acc'});
    writetable(timetable2table(T), fullfile(outDir,[name '_proc.csv']));
    
    end