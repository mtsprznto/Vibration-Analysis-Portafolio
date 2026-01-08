% matlab_scripts/batch_preprocess.m
% Procesa todas las señales crudas en data/raw/ y guarda resultados en data/proc/

inDir = 'data/raw';   % carpeta con los .mat originales
outDir = 'data/proc'; % carpeta donde se guardarán los procesados

% Listar todos los archivos .mat en la carpeta
files = dir(fullfile(inDir, '*.mat'));

% Iterar sobre cada archivo
for k = 1:length(files)
    inFile = fullfile(files(k).folder, files(k).name);
    fprintf('Procesando %s...\n', files(k).name);

    % Llamar a tu función de preprocesamiento
    preprocess_signal(inFile, outDir);
end

disp('Procesamiento batch completado.');