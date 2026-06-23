#ifndef __safe_tensors_utils__
#define __safe_tensors_utils__

#if !defined(SAFETENSORS_CPP_NO_IMPLEMENTATION)
#define SAFETENSORS_CPP_IMPLEMENTATION
#endif
#include "safetensors.hh"

#include <map>

bool load_saftensor_file(std::string &filename, safetensors::safetensors_t *st, bool use_mmap)
{
    // first,load the saftensor file
    std::string warn, err;

    bool ret = false;
    if (use_mmap)
    {
        ret= safetensors::mmap_from_file(filename, st, &warn, &err);
    }
    else
    {
        ret = safetensors::load_from_file(filename, st, &warn, &err);
    }

    if (warn.size())
    {
        std::cout << "WARN: " << warn << "\n";
    }

    if (!ret)
    {
        std::cerr << "Failed to load: " << filename << "\n";
        std::cerr << "  ERR: " << err << "\n";

        return false;
    }

    // Check if data_offsets are valid.
    if (!safetensors::validate_data_offsets(*st, err))
    {
        std::cerr << "Invalid data_offsets\n";
        std::cerr << err << "\n";

        return false;
    }
    return true;

}


std::string to_string(safetensors::dtype dtype, const uint8_t *data)
{
    switch (dtype)
    {
    case safetensors::dtype::kBOOL:
    {
        return std::to_string(data[0] ? 1 : 0);
    }
    case safetensors::dtype::kUINT8:
    {
        return std::to_string(data[0]);
    }
    case safetensors::dtype::kINT8:
    {
        return std::to_string(*reinterpret_cast<const int8_t *>(data));
    }
    case safetensors::dtype::kUINT16:
    {
        return std::to_string(*reinterpret_cast<const uint16_t *>(data));
    }
    case safetensors::dtype::kINT16:
    {
        return std::to_string(*reinterpret_cast<const int16_t *>(data));
    }
    case safetensors::dtype::kUINT32:
    {
        return std::to_string(*reinterpret_cast<const uint32_t *>(data));
    }
    case safetensors::dtype::kINT32:
    {
        return std::to_string(*reinterpret_cast<const int32_t *>(data));
    }
    case safetensors::dtype::kUINT64:
    {
        return std::to_string(*reinterpret_cast<const uint64_t *>(data));
    }
    case safetensors::dtype::kINT64:
    {
        return std::to_string(*reinterpret_cast<const int64_t *>(data));
    }
    case safetensors::dtype::kFLOAT16:
    {
        return std::to_string(safetensors::fp16_to_float(
            *reinterpret_cast<const uint16_t *>(data)));
    }
    case safetensors::dtype::kBFLOAT16:
    {
        return std::to_string(safetensors::bfloat16_to_float(
            *reinterpret_cast<const int64_t *>(data)));
    }
    case safetensors::dtype::kFLOAT32:
    {
        return std::to_string(*reinterpret_cast<const float *>(data));
    }
    case safetensors::dtype::kFLOAT64:
    {
        return std::to_string(*reinterpret_cast<const double *>(data));
    }
    }

    return std::string("???");
}
//
// print tensor in linearized 1D array
// In safetensors, data is not strided(tightly packed)
//
std::string to_string_snipped(const safetensors::tensor_t &t,
                              const uint8_t *databuffer, size_t N = 8)
{
    std::stringstream ss;
    size_t nitems = safetensors::get_shape_size(t);
    size_t itembytes = safetensors::get_dtype_bytes(t.dtype);

    if ((N == 0) || ((N * 2) >= nitems))
    {
        ss << "[";
        for (size_t i = 0; i < nitems; i++)
        {
            if (i > 0)
            {
                ss << ", ";
            }
            ss << to_string(t.dtype, databuffer + t.data_offsets[0] + i * itembytes);
        }
        ss << "]";
    }
    else
    {
        ss << "[";
        size_t head_end = (std::min)(N, nitems);
        size_t tail_start = (std::max)(nitems - N, head_end);

        for (size_t i = 0; i < head_end; i++)
        {
            if (i > 0)
            {
                ss << ", ";
            }
            ss << to_string(t.dtype, databuffer + t.data_offsets[0] + i * itembytes);
        }

        ss << ", ..., ";

        for (size_t i = tail_start; i < nitems; i++)
        {
            if (i > tail_start)
            {
                ss << ", ";
            }
            ss << to_string(t.dtype, databuffer + t.data_offsets[0] + i * itembytes);
        }

        ss << "]";
    }

    return ss.str();
}



uint8_t *get_tensor_data_ptr( const uint8_t *buffer_ptr, safetensors::tensor_t &st){

    //NOTE: remember the offset ins in byte 
    return  (( uint8_t *)buffer_ptr) + st.data_offsets[0];
}

std::map<std::string, int> name_to_tensor_index(safetensors::safetensors_t &st){
    std::map<std::string, int> name_to_idx_map;

    const uint8_t *databuffer{nullptr};
    if (st.mmaped)
    {
        databuffer = st.databuffer_addr;
    }
    else
    {
        databuffer = st.storage.data();
    }


    for (size_t i = 0; i < st.tensors.size(); i++)
    {
        std::string key = st.tensors.keys()[i];
        name_to_idx_map[key] = i;
    }    
    return name_to_idx_map;
}
void print_data_brief(safetensors::safetensors_t &st){
     const uint8_t *databuffer{nullptr};
    if (st.mmaped)
    {
        databuffer = st.databuffer_addr;
    }
    else
    {
        databuffer = st.storage.data();
    }

    for (size_t i = 0; i < st.tensors.size(); i++)
    {
        std::string key = st.tensors.keys()[i];
        safetensors::tensor_t tensor;
        st.tensors.at(i, &tensor);

        std::cout << key << ": "
                  << safetensors::get_dtype_str(tensor.dtype) << " ";
        std::cout << "[";
        for (size_t i = 0; i < tensor.shape.size(); i++)
        {
            if (i > 0)
            {
                std::cout << ", ";
            }
            std::cout << std::to_string(tensor.shape[i]);
        }
        std::cout << "]\n";

        std::cout << "  data_offsets["
                  << std::to_string(tensor.data_offsets[0]) << ", "
                  << std::to_string(tensor.data_offsets[1]) << "]\n";
        std::cout << "  " << to_string_snipped(tensor, databuffer) << "\n";
    }
   // Print metadata
    if (st.metadata.size())
    {
        std::cout << "\n";
        std::cout << "__metadata__\n";
        for (size_t i = 0; i < st.metadata.size(); i++)
        {
            std::string key = st.metadata.keys()[i];
            std::string value;
            st.metadata.at(i, &value);

            std::cout << "  " << key << ":" << value << "\n";
        }
    }    
}

#endif