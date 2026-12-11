
% Clean workspace
clear;
close all;

% Feature selection
% 1:GLCM; 2:Gabor; 3:LBP; 4:Fractal measures;
% 5:all; 6: N/C; 7:Image entropy; 
FeatureSelection = 3;

% begin recording time.
tic
% [~, text] = xlsread('Dataset_2.xlsx');%text = text(2:49721,:);
% data = text(:,1);
% for i = 1:size(data, 1)
%     if ischar(data{i,1}) || isstring(data{i,1})
%         parts = split(data{i,1}, '_');
%         if numel(parts) >= 3
%             % Keep part 1 and part 3, then add .tif
%             new_name = sprintf('%s_%s.tif', parts{1}, parts{3});
%             data{i,1} = new_name;
%         end
%     end
% end
% text(:,1) = data;
load('text.mat');
cat1 = text(:,1);
cat1 = categorical(cat1);
cat2 = text(:,2);
cat2 = categorical(cat2);

CatLabel(cat2=="Tumor") = 1;
CatLabel(cat2=="Normal") = 0;
CatLabel = CatLabel';


% Read patch file name list file
% [temp, FileNameList] = xlsread("Ver5NewFile.xlsx");
FileNameList = text(:,1);
DataArrayLength = length(FileNameList); % Number of patches.

% Load the sample data.
% load('Ver5_LBP.mat');
% Data3 = LBP_Vector;
Data3 = xlsread('LBP.xlsx');


load('SampleIndices.mat');  % Load SampleIndices array.

for i = 1:76
    if SampleIndices(i) == 1
        SampleIndices(i) = 2;
    else SampleIndices(i) = 1;
    end
end

load('nFold.mat');  % Load nFold number.
SampleID = [72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 88 90 91 92 93 94 95 96 97 98 ...
    99 100 101 103 104 105 106 109 110 111 112 113 114 118 119 120 122 123 124 125 126 ...
    127 128 129 130 131 132 133 134 135 136 137 138 139 140 141 142 143 144 145 146 ...
    149 154 160 165 166 169 172 173 174 179];   % Load SampleID array.
SampleSize = length(SampleID);
SampleLabel = [0 1 0 1 1 1 1 1 0 1 1 0 1 1 1 1 1 1 1 1 1 1 0 1 0 1 0 1 1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 1 0 0 0 0 0 0 1 1 0 1 1 0 0 1 0 0 1 0 0 0 0 0 0 1 0 1 0 0 0 1 1 ];% Load SampleLabel array.
% SampleLabel = [1 1 1 1 1 0 1 0 1 0 1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 1 0 0 0 0 0 1 0 1 1 0 0 1 0 0 1 0 0 0 0 0 0 1 0 1 0 0 0 1 1 ];% Load SampleLabel array.
% SampleID = [91 92 93 94 95 96 97 98 ...
%     99 100 101 103 104 105 106 109 110 111 112 113 118 119 120 122 123 124 125 126 ...
%     127 128 130 131 133 134 135 136 137 138 139 140 141 142 143 144 145 146 ...
%     149 154 160 165 166 169 172 173 174 179];   % Load SampleID array.
% SampleSize = length(SampleID);
% k fold cross-validation at sample level.
% nFold = 2;
for iterFold = 1:nFold
    % Display progress
    disp(iterFold);
  
    % Prepare training & test data for patch-level classifier.
    TrainLabel = logical(ones(DataArrayLength,1));
    TestLabel = logical(ones(DataArrayLength,1));
    for iterPatch = 1:DataArrayLength
        PatchSampleID = ExtractSampleID(FileNameList(iterPatch));
        % disp(PatchSampleID);
        PatchSamplePosition = ReverseSamplePos(PatchSampleID, SampleID);
        if (SampleIndices(PatchSamplePosition)==iterFold)
            TrainLabel(iterPatch)=0;
        else
            TestLabel(iterPatch)=0;
        end
    end
end
% % Feature scaling to [0 1].
[Data3_, minValue3, maxValue3]  = FeatureScaling(Data3,TrainLabel); 
ScalingParameterMin = [minValue3];
ScalingParameterMax = [maxValue3];                       

switch (FeatureSelection)

    case (3)
        Data = Data3_;

end

% Train the patch-level classifier.
% Logistic regressionXXX  --- SVM
PatchClassifier = fitcsvm(Data(TrainLabel,:), CatLabel(TrainLabel,:), ...
        'KernelFunction','rbf','BoxConstraint',5);
ScoreCVSVMModel = fitSVMPosterior(PatchClassifier);
            
% Generate classification maps for full UV images.
for iterSample = 1:SampleSize
    if (SampleIndices(iterSample)==iterFold)
        SampleFileName = strcat('S',num2str(SampleID(iterSample)),'.mat');
        load(SampleFileName);
        CurrentImageGrids = PatchGrids;
        SAMPLE_ID = SampleID(iterSample);
        [Size_Y, Size_X] = size(CurrentImageGrids);
        % Initialize results maps.
        PatchPrediction = zeros(Size_Y, Size_X);
        PatchScore = zeros(Size_Y, Size_X);
        % Scan the full UV image for patch classification.
        for iterX = 1 : Size_X
            for iterY = 1 : Size_Y
                if (CurrentImageGrids(iterY,iterX)==1)
                    SinglePatchFeature = GetNewPatchFeature(SAMPLE_ID,FeatureSelection,iterY,iterX,ScalingParameterMin,ScalingParameterMax);
                    [class, score] = predict(ScoreCVSVMModel, SinglePatchFeature);
                    PatchPrediction(iterY,iterX) = class;
                    % Scores for tumor.
                    % classification scores are posterior probabilities for logistic regression.
                    PatchScore(iterY,iterX) = score(2);
                end
            end
        end
        % Save maps.
        DecisionMapFileName = strcat('LBP_NoSMOTE_SVM_Decision',num2str(SampleID(iterSample)),'.mat');
        ProbMapFileName = strcat('LBP_NoSMOTE_SVM_Probability',num2str(SampleID(iterSample)),'.mat');
        save(DecisionMapFileName,'PatchPrediction');

        save(ProbMapFileName,'PatchScore');
    end
    
    
end
    
% end
    
% End counting time
toc



%%
function outputSampleID = ExtractSampleID(cellFileName)
    strFileName = cell2str(cellFileName);
    startLocation = 3;
    endLocation = strfind(strFileName,'_');
    SampleID = strFileName(startLocation:endLocation(1)-1);
    outputSampleID = str2num(SampleID);
end
%%
function outputSamplePos = ReverseSamplePos(PatchSampleID,SampleID)
    SampleNum = length(SampleID);
    for i=1:SampleNum
        if (SampleID(i)==PatchSampleID)
            outputSamplePos = i;
            return;
        end
    end
end

%%
function SinglePatchFeature = GetNewPatchFeature(SampleID,FeatureSelection,iterY,iterX,ScalingParameterMin,ScalingParameterMax)
    % Load the sample data.
    % FileName = strcat('GLCM',num2str(SampleID),'.mat');
    % load(FileName,'GLCM_Vector');
    % Data1_ = GLCM_Vector(iterY,iterX,:);
    % Data1 = NaN(1,size(Data1_,3));
    % Data1(:) = Data1_(1,:);
    % 
    % FileName = strcat('Gabor',num2str(SampleID),'.mat');
    % load(FileName,'Gabor_Vector');
    % Data2_ = Gabor_Vector(iterY,iterX,:);
    % Data2 = NaN(1,size(Data2_,3));
    % Data2(:) = Data2_(1,:);    
    
    % FileName = strcat('LBP',num2str(SampleID),'.mat');
    FileName = strcat('LBP',num2str(SampleID),'.mat');
    load(FileName,'LBP_Vector');
    Data3_ = LBP_Vector(iterY,iterX,:);
    Data3 = NaN(1,size(Data3_,3));
    Data3(:) = Data3_(1,:);    
    
    % FileName = strcat('Fractal',num2str(SampleID),'.mat');
    % load(FileName,'Fractal_Vector');
    % Data4 = Fractal_Vector(iterY,iterX);
    % 
    % FileName = strcat('Lacunarity',num2str(SampleID),'.mat');
    % load(FileName,'Lacunarity_Vector');
    % Data5 = Lacunarity_Vector(iterY,iterX);
    
    % FileName = strcat('NC',num2str(SampleID),'.mat');
    % FileName = strcat('NC',num2str(SampleID),'.mat');
    % load(FileName,'NC_Vector');
    % Data6 = NC_Vector(iterY,iterX);
    
    % FileName = strcat('Entropy',num2str(SampleID),'.mat');
    % load(FileName,'Entropy_Vector');
    % Data7 = Entropy_Vector(iterY,iterX);
    
    % Feature scaling
    % Data1_ = (Data1-ScalingParameterMin(1))/(ScalingParameterMax(1)-ScalingParameterMin(1));
    % Data2_ = (Data2-ScalingParameterMin(2))/(ScalingParameterMax(2)-ScalingParameterMin(2));
    Data3_ = (Data3-ScalingParameterMin(1))/(ScalingParameterMax(1)-ScalingParameterMin(1));
    % Data4_ = (Data4-ScalingParameterMin(4))/(ScalingParameterMax(4)-ScalingParameterMin(4));
    % Data5_ = (Data5-ScalingParameterMin(5))/(ScalingParameterMax(5)-ScalingParameterMin(5));
    % Data6_ = (Data6-ScalingParameterMin(2))/(ScalingParameterMax(2)-ScalingParameterMin(2));
    % Data7_ = (Data7-ScalingParameterMin(7))/(ScalingParameterMax(7)-ScalingParameterMin(7));
    
    % Feature selection
    % 1:GLCM; 2:Gabor; 3:LBP; 4:Fractal measures;
    % 5:all; 6: N/C; 7:Image entropy; 
    switch (FeatureSelection)
        case (1)
            Data = Data1_;
        case (2)
            Data = Data2_;
        case (3)
            Data = Data3_;
        case (4)
            Data = [Data4_ Data5_];
        case (5)
            Data = [Data3_ Data6_];
        case (6)
            Data = Data6_;
        case (7)
            Data = Data7_;
    end
    SinglePatchFeature = Data;
end