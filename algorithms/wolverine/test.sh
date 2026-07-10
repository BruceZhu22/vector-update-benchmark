declare -A deletemodelmap;
deletemodelmap['Do']=0
deletemodelmap['DwFC']=1
deletemodelmap['Wolverine']=2
deletemodelmap['WolverinePro']=3
deletemodelmap['WolverineProMax']=4

dataset_type='sift_1M' #
M=16
ef=200
candLimit=32
thr=48
circul_sum=10
delete_rate=0.05
delete_model='WolverineProMax'

dataset_path='../../datasets/sift/sift_base.fbin'
query_set_path='../../datasets/sift/sift_query.fbin'
groundtruth_path='../../datasets/sift/sift_groundtruth_k100.bin'
index_path_path='./index/'${dataset_type}'_M'${M}'_ef'${ef}
search_result_path='./result/TESThnsw_'${dataset_type}'_'${delete_model}'_M'${M}'_ef'${ef}'_thr'${thr}'_Drate'${delete_rate}'_candLimit'${candLimit}'.csv'

make GRAPH=HNSW clean
make GRAPH=HNSW
./hnsw_Wolverine_test ${M} ${ef} ${candLimit} ${thr} ${circul_sum} ${delete_rate} ${deletemodelmap[$delete_model]} ${dataset_path} ${query_set_path} ${groundtruth_path} ${search_result_path} ${index_path_path}




