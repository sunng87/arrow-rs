//! Computation kernels on Arrow Collection Arrays: List and Struct

use std::sync::Arc;

use arrow_array::types::UInt64Type;
use arrow_array::{
    Array, ArrayRef, ListArray, NullArray, PrimitiveArray, StringArray, StructArray, UInt32Array,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{ArrowError, DataType};

use crate::take::take;

/// Return value at given field name
fn struct_index_access(left: &StructArray, right: &StringArray) -> Result<ArrayRef, ArrowError> {
    // Check that the string array has exactly one value
    if right.len() != 1 {
        return Err(ArrowError::InvalidArgumentError(
            "Field name array must contain exactly one element".to_string(),
        ));
    }

    // Get the field name
    let field_name = right.value(0);

    // Find the field in the struct
    if let Some(field_index) = left.fields().iter().position(|f| f.name() == field_name) {
        // Return the column at that index
        Ok(left.column(field_index).clone())
    } else {
        // Field not found, return null array
        Ok(Arc::new(NullArray::new(left.len())))
    }
}

/// Return value at given index
fn list_index_access(
    left: &ListArray,
    right: &PrimitiveArray<UInt64Type>,
) -> Result<ArrayRef, ArrowError> {
    // Check that the index array has exactly one value
    if right.len() != 1 {
        return Err(ArrowError::InvalidArgumentError(
            "Index array must contain exactly one element".to_string(),
        ));
    }

    // Get the index value
    let index = right.value(0) as usize;

    let offsets = left.value_offsets();
    let mut indices = Vec::with_capacity(left.len());
    let mut validity = Vec::with_capacity(left.len());

    for i in 0..left.len() {
        if left.is_null(i) {
            indices.push(0);
            validity.push(false);
        } else {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            let len = end - start;

            if index < len {
                indices.push((start + index) as u32);
                validity.push(true);
            } else {
                indices.push(0);
                validity.push(false);
            }
        }
    }

    let null_buffer = NullBuffer::from(validity);
    let indices_array = UInt32Array::new(indices.into(), Some(null_buffer));

    take(left.values().as_ref(), &indices_array, None)
}

/// Perform Arrow op on a collection array and index array
pub fn index_access_op_dyn(left: &dyn Array, right: &dyn Array) -> Result<ArrayRef, ArrowError> {
    match (left.data_type(), right.data_type()) {
        (DataType::Struct(_), DataType::Utf8 | DataType::Utf8View) => {
            let left = left.as_any().downcast_ref::<StructArray>().unwrap();
            let right = right.as_any().downcast_ref::<StringArray>().unwrap();
            struct_index_access(left, right)
        }
        (DataType::List(_), DataType::UInt64) => {
            let left = left.as_any().downcast_ref::<ListArray>().unwrap();
            let right = right
                .as_any()
                .downcast_ref::<PrimitiveArray<UInt64Type>>()
                .unwrap();
            list_index_access(left, right)
        }
        _ => Ok(Arc::new(NullArray::new(left.len()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::builder::{Int32Builder, ListBuilder, StringBuilder, StructBuilder};
    use arrow_schema::{Field, Fields};

    #[test]
    fn test_list_index_access() {
        // Create a list array of strings
        let mut list_builder = ListBuilder::new(StringBuilder::new());

        // Add lists: ["a", "b", "c"], ["d", "e"], ["f"]
        list_builder.values().append_value("a");
        list_builder.values().append_value("b");
        list_builder.values().append_value("c");
        list_builder.append(true);

        list_builder.values().append_value("d");
        list_builder.values().append_value("e");
        list_builder.append(true);

        list_builder.values().append_value("f");
        list_builder.append(true);

        let list_array = list_builder.finish();

        // Test accessing index 0
        let index_array = PrimitiveArray::<UInt64Type>::from(vec![0]);
        let result = list_index_access(&list_array, &index_array).unwrap();
        let string_array = result.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(string_array.len(), 3);
        assert_eq!(string_array.value(0), "a");
        assert_eq!(string_array.value(1), "d");
        assert_eq!(string_array.value(2), "f");

        // Test accessing index 1
        let index_array = PrimitiveArray::<UInt64Type>::from(vec![1]);
        let result = list_index_access(&list_array, &index_array).unwrap();
        let string_array = result.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(string_array.len(), 3);
        assert_eq!(string_array.value(0), "b");
        assert_eq!(string_array.value(1), "e");
        assert!(string_array.is_null(2)); // Index 1 doesn't exist in third list

        // Test accessing out-of-bounds index
        let index_array = PrimitiveArray::<UInt64Type>::from(vec![5]);
        let result = list_index_access(&list_array, &index_array).unwrap();
        let string_array = result.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(string_array.len(), 3);
        assert!(string_array.is_null(0));
        assert!(string_array.is_null(1));
        assert!(string_array.is_null(2));

        // Test error case: multiple indices
        let index_array = PrimitiveArray::<UInt64Type>::from(vec![0, 1]);
        let result = list_index_access(&list_array, &index_array);
        assert!(result.is_err());
    }

    #[test]
    fn test_struct_index_access() {
        // Create a struct array with fields: name (string), age (int32), city (string)
        let name_field = Field::new("name", DataType::Utf8, false);
        let age_field = Field::new("age", DataType::Int32, false);
        let city_field = Field::new("city", DataType::Utf8, false);

        let fields = Fields::from(vec![name_field, age_field, city_field]);

        let mut struct_builder = StructBuilder::new(
            fields,
            vec![
                Box::new(StringBuilder::new()),
                Box::new(Int32Builder::new()),
                Box::new(StringBuilder::new()),
            ],
        );

        // Add some data
        struct_builder
            .field_builder::<StringBuilder>(0)
            .unwrap()
            .append_value("Alice");
        struct_builder
            .field_builder::<Int32Builder>(1)
            .unwrap()
            .append_value(25);
        struct_builder
            .field_builder::<StringBuilder>(2)
            .unwrap()
            .append_value("New York");
        struct_builder.append(true);

        struct_builder
            .field_builder::<StringBuilder>(0)
            .unwrap()
            .append_value("Bob");
        struct_builder
            .field_builder::<Int32Builder>(1)
            .unwrap()
            .append_value(30);
        struct_builder
            .field_builder::<StringBuilder>(2)
            .unwrap()
            .append_value("San Francisco");
        struct_builder.append(true);

        let struct_array = struct_builder.finish();

        // Test accessing the "age" field
        let field_name_array = StringArray::from(vec!["age"]);
        let result = struct_index_access(&struct_array, &field_name_array).unwrap();

        let age_array = result
            .as_any()
            .downcast_ref::<arrow_array::Int32Array>()
            .unwrap();
        assert_eq!(age_array.len(), 2);
        assert_eq!(age_array.value(0), 25);
        assert_eq!(age_array.value(1), 30);

        // Test accessing the "name" field
        let field_name_array = StringArray::from(vec!["name"]);
        let result = struct_index_access(&struct_array, &field_name_array).unwrap();

        let name_array = result.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(name_array.len(), 2);
        assert_eq!(name_array.value(0), "Alice");
        assert_eq!(name_array.value(1), "Bob");

        // Test field not found - should return null array
        let field_name_array = StringArray::from(vec!["nonexistent"]);
        let result = struct_index_access(&struct_array, &field_name_array).unwrap();
        let null_array = result.as_any().downcast_ref::<NullArray>().unwrap();
        assert_eq!(null_array.len(), 2);

        // Test error case: multiple field names
        let field_name_array = StringArray::from(vec!["name", "age"]);
        let result = struct_index_access(&struct_array, &field_name_array);
        assert!(result.is_err());
    }
}
