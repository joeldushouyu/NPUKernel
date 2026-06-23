#ifndef __safe_tensors_utils__
#define __safe_tensors_utils__

#include "safetensors.hh"

#include <map>
#include <iostream>
#include <sstream>




bool load_saftensor_file(std::string &filename, safetensors::safetensors_t *st, bool use_mmap);



std::string to_string(safetensors::dtype dtype, const uint8_t *data);

//
// print tensor in linearized 1D array
// In safetensors, data is not strided(tightly packed)
//
std::string to_string_snipped(const safetensors::tensor_t &t,
                              const uint8_t *databuffer, size_t N );



uint8_t *get_tensor_data_ptr( const uint8_t *buffer_ptr, safetensors::tensor_t &st);

std::map<std::string, int> name_to_tensor_index(safetensors::safetensors_t &st);
void print_data_brief(safetensors::safetensors_t &st);


template<typename T>
void retrieveDataPtr( std::string tensor_name, safetensors::safetensors_t &st, const uint8_t* st_ptr,
    std::map<std::string, int> tensor_name_id_map,

    // result
    safetensors::tensor_t &tensor,
    T** out_ptr
){

    // Check if tensor name exists in the map first
    if(tensor_name_id_map.find(tensor_name) == tensor_name_id_map.end()){
        std::cout << "Tensor name not found in map: " << tensor_name << std::endl;
        exit(-1);
    }

    bool val = st.tensors.at( tensor_name_id_map[tensor_name], &tensor );
    if(val == false){
        std::cout << "key not found for " << tensor_name << std::endl;
        exit(-1);
    }

    *out_ptr = reinterpret_cast<T*>(get_tensor_data_ptr(st_ptr, tensor));
    

}

#endif