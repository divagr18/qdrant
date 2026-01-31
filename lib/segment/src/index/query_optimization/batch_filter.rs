use bitvec::prelude::*;
use common::types::PointOffsetType;

pub type ConditionBatchCheckerFn<'a> = Box<dyn Fn(&[PointOffsetType]) -> BitVec + 'a>;

/// Thread-local reusable buffers to avoid repeated allocations
/// This significantly improves performance by reusing memory across batch checks
#[inline]
fn with_buffers<F, R>(capacity: usize, f: F) -> R
where
    F: FnOnce(&mut Vec<usize>, &mut Vec<PointOffsetType>) -> R,
{
    thread_local! {
        static INDEX_BUFFER: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
        static POINTS_BUFFER: std::cell::RefCell<Vec<PointOffsetType>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    INDEX_BUFFER.with_borrow_mut(|idx_buf| {
        POINTS_BUFFER.with_borrow_mut(|pts_buf| {
            idx_buf.clear();
            pts_buf.clear();
            idx_buf.reserve(capacity);
            pts_buf.reserve(capacity);
            f(idx_buf, pts_buf)
        })
    })
}

pub enum OptimizedBatchCondition<'a> {
    Checker(ConditionBatchCheckerFn<'a>),
    Filter(OptimizedBatchFilter<'a>),
}

pub struct OptimizedBatchMinShould<'a> {
    pub conditions: Vec<OptimizedBatchCondition<'a>>,
    pub min_count: usize,
}

pub struct OptimizedBatchFilter<'a> {
    pub should: Option<Vec<OptimizedBatchCondition<'a>>>,
    pub min_should: Option<OptimizedBatchMinShould<'a>>,
    pub must: Option<Vec<OptimizedBatchCondition<'a>>>,
    pub must_not: Option<Vec<OptimizedBatchCondition<'a>>>,
}

#[inline]
pub fn check_optimized_batch_filter(filter: &OptimizedBatchFilter, point_ids: &[PointOffsetType]) -> BitVec {
    let len = point_ids.len();
    if len == 0 {
        return BitVec::new();
    }

    let mut result = match &filter.must {
        Some(conditions) => check_must(conditions, point_ids),
        None => BitVec::repeat(true, len),
    };

    if result.not_any() {
        return result;
    }

    if let Some(conditions) = &filter.should {
        let should_result = check_should(conditions, point_ids);
        result &= should_result;
    }

    if result.not_any() {
        return result;
    }

    if let Some(min_should) = &filter.min_should {
        let min_should_result = check_min_should(min_should, point_ids);
        result &= min_should_result;
    }

    if result.not_any() {
        return result;
    }

    if let Some(conditions) = &filter.must_not {
        let must_not_result = check_must_not(conditions, point_ids);
        result &= must_not_result;
    }

    result
}

#[inline]
pub fn check_condition(condition: &OptimizedBatchCondition, point_ids: &[PointOffsetType]) -> BitVec {
    match condition {
        OptimizedBatchCondition::Filter(filter) => check_optimized_batch_filter(filter, point_ids),
        OptimizedBatchCondition::Checker(checker) => checker(point_ids),
    }
}

#[inline]
fn check_should(conditions: &[OptimizedBatchCondition], point_ids: &[PointOffsetType]) -> BitVec {
    if conditions.is_empty() {
        return BitVec::repeat(false, point_ids.len());
    }

    let mut result = check_condition(&conditions[0], point_ids);
    
    if result.all() {
        return result;
    }

    // Only check points that haven't matched yet
    // This is the key optimization - each subsequent condition only checks unmatched points
    for condition in &conditions[1..] {
        if result.all() {
            break;
        }
        
        let unmatched_count = result.count_zeros();
        if unmatched_count == 0 {
            break;
        }
        
        // Use thread-local buffers to avoid allocations - single closure for both buffers
        with_buffers(unmatched_count, |unmatched_indices, unmatched_points| {
            // Collect indices and points in a single pass
            for idx in result.iter_zeros() {
                unmatched_indices.push(idx);
                // SAFETY: idx comes from iter_zeros which is bounded by result.len() == point_ids.len()
                unmatched_points.push(point_ids[idx]);
            }
            
            // Check condition only on unmatched points
            let condition_result = check_condition(condition, unmatched_points);
            
            // Map results back to original positions using raw slice for speed
            let indices = unmatched_indices.as_slice();
            for (subset_idx, &original_idx) in indices.iter().enumerate() {
                // SAFETY: subset_idx is bounded by condition_result.len()
                if condition_result[subset_idx] {
                    result.set(original_idx, true);
                }
            }
        });
    }
    result
}

#[inline]
fn check_min_should(min_should: &OptimizedBatchMinShould, point_ids: &[PointOffsetType]) -> BitVec {
    if min_should.min_count == 0 {
        return BitVec::repeat(true, point_ids.len());
    }
    
    if min_should.min_count == 1 {
        return check_should(&min_should.conditions, point_ids);
    }
    
    let len = point_ids.len();
    if len == 0 {
         return BitVec::new();
    }
    
    // Early termination: if we don't have enough conditions, all points fail
    if min_should.min_count > min_should.conditions.len() {
        return BitVec::repeat(false, len);
    }
    
    // Optimization: Use compact counting with early termination
    let mut counts = vec![0u8; len];
    let min_count_u8 = min_should.min_count as u8;
    
    for condition in &min_should.conditions {
        let condition_result = check_condition(condition, point_ids);
        for (i, matched) in condition_result.iter().enumerate() {
            if *matched {
                counts[i] += 1;
            }
        }
    }
    
    let mut result = BitVec::with_capacity(len);
    for count in counts {
        result.push(count >= min_count_u8);
    }
    result
}

#[inline]
fn check_must(conditions: &[OptimizedBatchCondition], point_ids: &[PointOffsetType]) -> BitVec {
    if conditions.is_empty() {
        return BitVec::repeat(true, point_ids.len());
    }

    let mut result = check_condition(&conditions[0], point_ids);
    
    if result.not_any() {
        return result;
    }

    // Only check points that still match (are true)
    // This is the key optimization - each subsequent condition only checks still-matching points
    for condition in &conditions[1..] {
        if result.not_any() {
            break;
        }
        
        let matching_count = result.count_ones();
        if matching_count == 0 {
            break;
        }
        
        // Use thread-local buffers to avoid allocations - single closure for both buffers
        with_buffers(matching_count, |matching_indices, matching_points| {
            // Collect indices and points in a single pass
            for idx in result.iter_ones() {
                matching_indices.push(idx);
                // SAFETY: idx comes from iter_ones which is bounded by result.len() == point_ids.len()
                matching_points.push(point_ids[idx]);
            }
            
            // Check condition only on matching points
            let condition_result = check_condition(condition, matching_points);
            
            // Map results back - set unmatched to false
            let indices = matching_indices.as_slice();
            for (subset_idx, &original_idx) in indices.iter().enumerate() {
                // SAFETY: subset_idx is bounded by condition_result.len()
                if !condition_result[subset_idx] {
                    result.set(original_idx, false);
                }
            }
        });
    }
    result
}

#[inline]
fn check_must_not(conditions: &[OptimizedBatchCondition], point_ids: &[PointOffsetType]) -> BitVec {
    if conditions.is_empty() {
         return BitVec::repeat(true, point_ids.len());
    }

    let len = point_ids.len();
    let mut result = BitVec::repeat(true, len);

    // Only check points that still pass (are true)
    // Points that are already false don't need to be checked
    for condition in conditions {
        if result.not_any() {
            break;
        }
        
        let passing_count = result.count_ones();
        if passing_count == 0 {
            break;
        }
        
        // Use thread-local buffers to avoid allocations - single closure for both buffers
        with_buffers(passing_count, |passing_indices, passing_points| {
            // Collect indices and points in a single pass
            for idx in result.iter_ones() {
                passing_indices.push(idx);
                // SAFETY: idx comes from iter_ones which is bounded by result.len() == point_ids.len()
                passing_points.push(point_ids[idx]);
            }
            
            // Check condition only on passing points
            let condition_result = check_condition(condition, passing_points);
            
            // For must_not: if condition matches, point fails
            let indices = passing_indices.as_slice();
            for (subset_idx, &original_idx) in indices.iter().enumerate() {
                if condition_result[subset_idx] {
                    result.set(original_idx, false);
                }
            }
        });
    }
    result
}
